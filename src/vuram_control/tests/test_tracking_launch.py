"""Unified controller selection and transport roles without running a robot."""
from pathlib import Path
import shlex

import pytest
import rospkg
import roslaunch
from roslaunch import substitution_args


PACKAGE = Path(__file__).resolve().parents[1]
CONTROLLERS = {'policy': ('policy_inference', 'policy_inference_node.py'),
               'pd': ('pd_controller', 'pd_controller_node.py')}


@pytest.fixture
def expand(monkeypatch):
    paths = [str(PACKAGE.parent)] + rospkg.get_ros_paths()
    monkeypatch.setattr(substitution_args, '_rospack', rospkg.RosPack(ros_paths=paths))

    def load(*argv):
        config = roslaunch.config.ROSLaunchConfig()
        roslaunch.xmlloader.XmlLoader().load(
            str(PACKAGE / 'launch/tracking_deploy.launch'), config,
            argv=['enable_rviz:=false', 'learning_root:=/tmp/learning'] + list(argv), verbose=False)
        return config, {key: value.value for key, value in config.params.items()}
    return load


@pytest.mark.parametrize('controller', ['policy', 'pd'])
def test_only_selected_controller_and_one_shared_backend_start(expand, controller):
    config, params = expand('controller:='+controller)
    expected, executable = CONTROLLERS[controller]
    nodes = [node for node in config.nodes if node.name in ('policy_inference', 'pd_controller')]
    assert len(nodes) == 1 and nodes[0].name == expected and nodes[0].type == executable
    assert nodes[0].required
    for name in ('mavros', 'set_6dof_cmd', 'mavros_telemetry'):
        assert sum(node.name == name for node in config.nodes) == 1
    assert not any(node.name == 'boundary_loader' for node in config.nodes)
    other = 'pd_controller' if controller == 'policy' else 'policy_inference'
    assert not any(key.startswith('/'+other+'/') for key in params)
    assert params['/'+expected+'/ref_source'] == 'collect'
    assert params['/'+expected+'/ref_z_offset'] == 0.
    assert params['/set_6dof_cmd/arm_vehicle'] is False


def test_default_selects_policy_and_uses_shared_geometry_for_both_controllers(expand):
    config, params = expand()
    assert any(node.name == 'policy_inference' for node in config.nodes)
    assert params['/policy_inference/ref_speed'] == .6
    assert params['/policy_inference/figure8_ratio'] == .4
    config, params = expand('controller:=pd')
    assert params['/pd_controller/ref_speed'] == .6
    assert params['/pd_controller/figure8_ratio'] == .4
    assert params['/pd_controller/episode_len_s'] == 60.


@pytest.mark.parametrize('controller', ['policy', 'pd'])
def test_explicit_reference_and_custom_spec_reach_selected_entry(expand, tmp_path, controller):
    path = tmp_path/'spec with spaces.yaml'
    path.write_text((PACKAGE/'config/obs_act.yaml').read_text())
    config, params = expand('controller:='+controller, 'spec:='+str(path),
                            'episode_len_s:=30.0', 'ref_speed:=0.5', 'figure8_ratio:=0.6',
                            'ref_z_offset:=-0.5', 'dof_cmd_topic:=/robot/pwm',
                            'state_topic:=/robot/state', 'dvl_debounce:=0.3',
                            'command_interval_limit:=0.4', 'save_data:=false')
    name, _ = CONTROLLERS[controller]
    prefix = '/'+name+'/'
    for key, expected in [('ref_speed', .5), ('figure8_ratio', .6), ('ref_z_offset', -.5),
                          ('dvl_debounce', .3), ('command_interval_limit', .4), ('save_data', False)]:
        assert params[prefix+key] == expected
    for key in ('cmd_topic', 'ready_topic', 'enabled_topic', 'state_topic'):
        assert params[prefix+key] == params['/set_6dof_cmd/'+key]
    selected = next(node for node in config.nodes if node.name == name)
    if controller == 'policy':
        assert shlex.split(selected.args) == ['--spec', str(path), '--episode_len_s', '30.0']
    else:
        assert params[prefix+'spec'] == str(path)
        assert params[prefix+'episode_len_s'] == 30.


def test_policy_does_not_read_pd_gains(expand):
    _, params = expand('controller:=policy', 'pd_gains:=/does/not/exist.yaml')
    assert not any(key.startswith('/pd_controller/') for key in params)


@pytest.mark.parametrize('controller', ['policy', 'pd'])
@pytest.mark.parametrize('transport', ['local', 'lan'])
@pytest.mark.parametrize('save', [False, True])
@pytest.mark.parametrize('fixed', [False, True])
def test_lan_only_starts_required_upload_and_model_roles(expand, controller, transport, save, fixed):
    config, params = expand('controller:='+controller, 'transport_mode:='+transport,
                            'save_data:='+str(save).lower(),
                            'model_dir:='+('/tmp/fixed_policy' if fixed else ''))
    download = controller == 'policy' and not fixed
    needed = transport == 'lan' and (save or download)
    nodes = [node for node in config.nodes if node.type == 'lan_sync_node.py']
    assert len(nodes) == int(needed)
    name, _ = CONTROLLERS[controller]
    prefix = '/'+name+'/'
    assert params[prefix+'data_dir'] == '/tmp/learning/data/vnd/'+('lan/outbox' if transport == 'lan' else 'inbox')
    if controller == 'pd':
        assert not any(key.startswith(prefix+'model') for key in params)
    if needed:
        sync = '/'+controller+'_lan_sync/'
        assert nodes[0].name == controller+'_lan_sync'
        assert nodes[0].respawn and not nodes[0].required
        assert params[sync+'upload_data'] is save
        assert params[sync+'download_models'] is download
        assert params[sync+'data_dir'] == params[prefix+'data_dir']
        if controller == 'policy':
            assert params[sync+'model_root'] == params[prefix+'model_root']


@pytest.mark.parametrize('controller', ['none', 'PD', 'polciy', 'pid'])
def test_unknown_controller_is_rejected_before_launch(expand, controller):
    with pytest.raises((roslaunch.xmlloader.XmlParseException,
                        substitution_args.SubstitutionException, KeyError)):
        expand('controller:='+controller)

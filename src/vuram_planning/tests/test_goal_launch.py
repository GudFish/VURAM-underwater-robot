"""Goal selection, shared backend and controller options without starting ROS."""
from pathlib import Path
import shlex

import pytest
import rospkg
import roslaunch
from roslaunch import substitution_args

PACKAGE = Path(__file__).resolve().parents[1]


@pytest.fixture
def expand(monkeypatch):
    monkeypatch.setattr(substitution_args, '_rospack', rospkg.RosPack(
        ros_paths=[str(PACKAGE.parent)] + rospkg.get_ros_paths()))

    def load(entry='goal_deploy.launch', *argv):
        config = roslaunch.config.ROSLaunchConfig()
        roslaunch.xmlloader.XmlLoader().load(str(PACKAGE / 'launch' / entry), config,
            argv=['learning_root:=/tmp/learner'] + list(argv), verbose=False)
        return config, {k: v.value for k, v in config.params.items()}
    return load


@pytest.mark.parametrize('controller', ['policy', 'pd'])
def test_goal_entry_selects_one_controller_with_one_complete_stack(expand, controller):
    config, params = expand('goal_deploy.launch', 'controller:='+controller)
    name = 'policy_inference' if controller == 'policy' else 'pd_controller'
    for node_name in ('mavros', 'mavros_telemetry', 'set_6dof_cmd', 'goal_planner', 'rviz', name):
        assert sum(n.name == node_name for n in config.nodes) == 1
    other = 'pd_controller' if controller == 'policy' else 'policy_inference'
    assert not any(n.name == other or n.type == 'lan_sync_node.py' for n in config.nodes)
    assert not any(k.startswith('/'+other+'/') for k in params)
    assert params['/'+name+'/ref_source'] == 'external'
    assert params['/'+name+'/save_data'] is False
    assert params['/'+name+'/ref_topic'] == params['/goal_planner/ref_topic']
    assert params['/'+name+'/odom_topic'] == params['/goal_planner/odom_topic']
    assert next(n for n in config.nodes if n.name == 'goal_planner').required
    assert next(n for n in config.nodes if n.name == name).required
    assert params['/set_6dof_cmd/arm_vehicle'] is False
    if controller == 'pd':
        assert params['/pd_controller/kp_xyz'] == [80., 80., 60.]
        assert not any(k.startswith('/pd_controller/model') for k in params)


@pytest.mark.parametrize('controller', ['policy', 'pd'])
def test_goal_passes_dvl_bridge_options_to_tracking(expand, controller):
    config, params = expand('goal_deploy.launch', 'controller:='+controller,
                            'start_dvl:=true', 'dvl_to_mavros:=true', 'enable_rviz:=false')
    name = 'policy_inference' if controller == 'policy' else 'pd_controller'
    assert sorted(node.name for node in config.nodes if node.package == 'dvl_odometry') == [
        'dvl_to_mavros_node', 'dvl_velocity_node']
    assert sum(node.name == 'mavros' for node in config.nodes) == 1
    assert params['/goal_planner/odom_topic'] == '/mavros/local_position/odom'
    assert params['/'+name+'/odom_topic'] == '/mavros/local_position/odom'


@pytest.mark.parametrize('controller', ['policy', 'pd'])
@pytest.mark.parametrize('start', [False, True])
def test_dvl_selection_and_all_reference_frames_are_consistent(expand, controller, start):
    config, params = expand('goal_deploy.launch', 'controller:='+controller,
        'odom_source:=dvl', 'start_dvl:='+str(start).lower(),
        'odom_topic:=/robot/dvl/odom', 'viz_frame_id:=robot_odom',
        'dvl_ip:=192.168.1.96', 'dvl_odom_rate:=30')
    name = 'policy_inference' if controller == 'policy' else 'pd_controller'
    for prefix in ('/'+name+'/', '/goal_planner/'):
        assert params[prefix+'odom_topic'] == '/robot/dvl/odom'
        assert params[prefix+'viz_frame_id'] == 'robot_odom'
    assert params['/'+name+'/dvl_mode'] == 'dvl_fused'
    assert params['/'+name+'/check_mavros_imu'] is False
    assert not any(n.name in ('tf_baselink_map_node', 'mavros_telemetry') for n in config.nodes)
    assert sum(n.name == 'dvl_odometry_node' for n in config.nodes) == int(start)
    if start:
        assert params['/dvl_odometry_node/odom_topic'] == '/robot/dvl/odom'
        assert params['/dvl_odometry_node/odom_frame'] == 'robot_odom'
        assert params['/dvl_velocity_node/ip'] == '192.168.1.96'


@pytest.mark.parametrize('controller', ['policy', 'pd'])
def test_custom_interfaces_and_planning_options_reach_both_consumers(expand, controller):
    config, params = expand('goal_deploy.launch', 'controller:='+controller,
        'dof_cmd_topic:=/robot/cmd', 'ready_topic:=/robot/ready',
        'enabled_topic:=/robot/enabled', 'state_topic:=/robot/state',
        'goal_topic:=/robot/goal', 'ref_topic:=/robot/ref', 'ref_timeout:=0.4',
        'desired_speed:=0.5', 'publish_rate:=25', 'twist_in_world:=true',
        'enable_rviz:=false', 'enable_viz:=false', 'command_interval_limit:=0.3')
    prefix = '/'+('policy_inference' if controller == 'policy' else 'pd_controller')+'/'
    for key in ('cmd_topic', 'ready_topic', 'enabled_topic', 'state_topic'):
        assert params[prefix+key] == params['/set_6dof_cmd/'+key]
    assert params['/goal_planner/goal_topic'] == '/robot/goal'
    assert params['/goal_planner/ref_topic'] == params[prefix+'ref_topic'] == '/robot/ref'
    assert params['/goal_planner/twist_in_world'] is params[prefix+'twist_in_world'] is True
    assert params['/goal_planner/desired_speed'] == .5
    assert params['/goal_planner/publish_rate'] == 25
    assert params[prefix+'ref_timeout'] == .4
    assert params[prefix+'command_interval_limit'] == .3
    assert params['/goal_planner/enable_viz'] is params[prefix+'viz'] is False
    assert not any(n.name == 'rviz' for n in config.nodes)


def test_policy_model_paths_and_arguments_with_spaces(expand):
    config, params = expand('goal_deploy.launch',
        'model_root:=/tmp/model cache', 'model_dir:=/tmp/fixed snapshot',
        'spec:=/tmp/spec with spaces.yaml', 'inference_threads:=3', 'save_data:=false')
    assert params['/policy_inference/model_root'] == '/tmp/model cache'
    assert params['/policy_inference/model_dir'] == '/tmp/fixed snapshot'
    assert params['/policy_inference/inference_threads'] == 3
    args = shlex.split(next(n for n in config.nodes if n.name == 'policy_inference').args)
    assert args[:2] == ['--spec', '/tmp/spec with spaces.yaml']


def test_pd_loads_custom_gains_and_ignores_policy_options(expand, tmp_path):
    gains = tmp_path/'pd.yaml'
    gains.write_text('kp_xyz: [1, 2, 3]\nref_source: collect\n')
    _, params = expand('goal_deploy.launch', 'controller:=pd', 'pd_gains:='+str(gains),
                       'model_root:=/missing', 'model_dir:=/missing')
    assert params['/pd_controller/kp_xyz'] == [1, 2, 3]
    assert params['/pd_controller/ref_source'] == 'external'


@pytest.mark.parametrize('fixed,expected', [('', 1), ('/tmp/fixed', 0)])
def test_lan_goal_policy_only_downloads_models(expand, fixed, expected):
    config, params = expand('goal_deploy.launch', 'transport_mode:=lan', 'model_dir:='+fixed)
    assert sum(n.type == 'lan_sync_node.py' for n in config.nodes) == expected
    if expected:
        assert params['/policy_lan_sync/upload_data'] is False
        assert params['/policy_lan_sync/download_models'] is True


def test_lan_pd_goal_needs_no_transport(expand):
    config, _ = expand('goal_deploy.launch', 'controller:=pd', 'transport_mode:=lan')
    assert not any(n.type == 'lan_sync_node.py' for n in config.nodes)


def test_invalid_controller_fails_before_starting(expand):
    with pytest.raises(roslaunch.xmlloader.XmlParseException):
        expand('goal_deploy.launch', 'controller:=pid')

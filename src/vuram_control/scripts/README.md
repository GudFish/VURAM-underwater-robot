# 基控制器

基控制器由AUV_ctrl_6dof.launch统一启动，启动时需设置定位源，默认使用ardusub的定位源（需GPS），如需使用DVL，需要设置`use_dvl:=true odom_source:=dvl`

此外，在实际飞控中，需设置`SYSID_MYGCS=1`以使用mavros的控制命令（如果需切换QGC控制，则设置`SYSID_MYGCS=255`）

# 轨迹跟踪控制与数据采集

统一入口为 `tracking_deploy.launch`，通过 `controller:=policy`（默认）或
`controller:=pd` 选择控制器。它们复用水平 figure8、可视化、控制保护和 H5 导出，
每次启动用当前位置、航向和深度定位轨迹；运行中的各圈不重新定位。
两种控制器均默认 `save_data:=true`，每完成一圈导出一个训练端 schema v4 H5。
公共参数、底层启动和控制器选择在 `tracking_deploy.launch` 维护；
`policy_deploy.launch` 维护模型路径、设备、推理线程和策略节点，
`pd_deploy.launch` 维护增益文件和 PD 节点。两者分别决定 LAN 同步的模型下载行为，
共享 `tracking_lan_sync.launch` 的传输配置与进程启动。
三个入口均可直接启动，原有命令及参数仍可使用。

例如，策略专用参数 `model_root`、`model_dir`、`device`、`inference_threads`
在 `policy_deploy.launch` 修改；PD 专用参数 `pd_gains` 在 `pd_deploy.launch` 修改。
轨迹、定位、`save_data`、LAN 地址及控制保护等共用参数只需在
`tracking_deploy.launch` 修改一次。统一入口同样接受所选控制器的专有参数：

```bash
roslaunch vuram_control tracking_deploy.launch controller:=policy model_dir:=/path/to/policy_v000012
roslaunch vuram_control tracking_deploy.launch controller:=pd pd_gains:=/path/to/pd_gains.yaml
# 也可分别直接启动，仍只启动一套公共模块
roslaunch vuram_control policy_deploy.launch save_data:=false
roslaunch vuram_control pd_deploy.launch save_data:=false
```

在 RViz 中选择终点并规划轨迹时，使用 `vuram_planning` 的目标点入口，
同样支持两种控制器：

```bash
roslaunch vuram_planning goal_deploy.launch controller:=pd
roslaunch vuram_planning goal_deploy.launch controller:=policy
```

该入口设置 `ref_source=external`，共用定位与控制保护。目标点模式默认不保存 H5；
模型在本次启动时加载并保持版本。用法见 [`vuram_planning/README.md`](../../vuram_planning/README.md)。

两种控制器均支持 `ref_z_offset`（默认 `0.0`，单位米），将整条水平轨迹的 z
设为开始跟踪时实测初始 z 加上该偏移。ROS z 轴向上：负值表示更深，正值表示
更浅；例如 `ref_z_offset:=-0.5` 表示轨迹平面比机器人初始位置深 0.5 米。
偏移沿世界 z 轴应用，起始 XY 和切线航向仍由本次初始位置、航向确定。
满足启动门控后即使用偏移后的参考深度，所有圈保持同一平面；可视化和 H5
使用同一份参考。H5 的 `ref` 属性中保存 `anchor_position`、`z_offset_m` 和
偏移后的 `origin`，训练端可按原有参考生成器重建轨迹。

```bash
roslaunch vuram_control tracking_deploy.launch controller:=pd ref_z_offset:=-0.5 save_data:=false
roslaunch vuram_control tracking_deploy.launch controller:=policy ref_z_offset:=-0.5 save_data:=false
```

```bash
# 策略控制：正常保存，圈边界切换已准备好的新模型
roslaunch vuram_control tracking_deploy.launch controller:=policy
# PD 控制：正常保存，不需要策略快照
roslaunch vuram_control tracking_deploy.launch controller:=pd
# 仅测试：继续控制与可视化，不保存 H5
roslaunch vuram_control tracking_deploy.launch controller:=policy save_data:=false
roslaunch vuram_control tracking_deploy.launch controller:=pd save_data:=false
```

两种控制器共用默认周期 60 秒、峰值速度 0.6 m/s、幅值比例 `Ay/Ax=0.4`。
使用相同的 `episode_len_s`、`ref_speed`、`figure8_ratio` 及 `ref_z_offset`
即可对比相同的相对参考轨迹。默认 20 Hz 控制，一圈 1200 次
转移、1201 行状态；终点行只记录状态，不重复发送动作。未完成圈不会导出。

保存开启时，local 模式默认输出到
`~/mujoco_auv_env/data/vnd/inbox`；LAN 模式默认输出到
`~/mujoco_auv_env/data/vnd/lan/outbox`，由独立同步进程上传，上位机持久化确认后
删除机载文件。两种控制器均支持 `transport_mode:=lan`、`lan_server_url`、
`robot_id`、`lan_token_file` 和 `data_dir`。LAN 配置参见
[`vuram_policy/README.md`](vuram_policy/README.md)。

`save_data:=false` 不启动 H5 写盘，不创建采集输出目录，也不上传先前留在
outbox 的文件。策略控制在 LAN 模式仍同步模型，按原有规则在圈边界切换；
PD 不需要模型，因此测试模式不启动 LAN 同步进程。该开关不放宽里程计、
飞控状态、使能和控制时序检查。

两种控制器均用 `odom_source` 切换定位。默认 `mavros` 读取
`/mavros/local_position/odom`，可视化使用 `map`；设为 `dvl` 后读取 `/dvl/odom`，
可视化使用 `odom`。`start_dvl` 默认 `false`，复用已启动的 DVL；设为 `true`
才在本次启动中启动 DVL 驱动及融合节点：

```bash
roslaunch vuram_control tracking_deploy.launch controller:=policy odom_source:=dvl start_dvl:=true save_data:=false
roslaunch vuram_control tracking_deploy.launch controller:=pd odom_source:=dvl start_dvl:=true save_data:=false
# 修改设备地址或融合方式，两种控制器使用相同参数
roslaunch vuram_control tracking_deploy.launch controller:=pd odom_source:=dvl start_dvl:=true \
  dvl_ip:=192.168.1.95 dvl_mode:=dvl_fused save_data:=false
```

`dvl_ip` 默认 `192.168.1.95`，`dvl_mode` 默认 `dvl_fused`，用设备内置 DR
位姿校正，并按 DVL 速度分段外推位置。`dvl_odom_rate` 默认 `20.0`，控制其
里程计发布率。角速度由相邻有效 DR 四元数的相对旋转除以时间间隔估计，再做
低通滤波，表达在当前 FLU 机体系，单位 rad/s。它约随 5 Hz DR 更新，20 Hz
输出保持最近有效估计，不等同于 20 Hz 实测陀螺。
第一帧、重置、间隔过大或姿态跳变后角速度未知，输出零并标记大协方差。
位置和线速度仍按原有算法输出；未用该估计外推姿态。详细字段与参数见
[`dvl_odometry/README.md`](../../dvl_odometry/README.md)。

`dvl_raw` 仍不估计角速度，未知值发布为零并配大协方差。
`dvl_raw` 直接输出约 5 Hz 的设备 DR，不能满足当前默认 20 Hz 控制所需的
启动门控，即使调高 `dvl_odom_rate` 也不会提高原始模式频率。
融合方式与测量有效性说明见 [`dvl_odometry/README.md`](../../dvl_odometry/README.md)。
20 Hz 是融合里程计发布率，不代表声学量测率；应确认真实速度、姿态及设备数据
持续有效，不能仅以话题频率判断 DVL 工作正常。控制器同时监听 DVL 的连接、
重置、速度有效性及原始数据时间；断连、开始重置、速度无效或超过 `dvl_timeout`
（默认 1.0 秒）未收到有效速度时停止控制，使用设备 DR 的模式还检查 DR。
`dvl_fused` 另需 `/dvl/angular_velocity_valid=true` 才开始跟踪，运行中估计
失效会回中停采；短暂失效后又恢复也不自动继续本次控制。
两种控制器仍要求里程计接收与
源时间戳频率不低于控制频率的 95%，最大相邻间隔不超过两个控制周期，运行中
消息超过 `odom_timeout`（默认 0.2 秒）未更新会停止控制。

如果 DVL 已由另一终端启动，使用 `start_dvl:=false` 避免重复连接设备：

```bash
# 终端一：唯一的 DVL 驱动，发布 odom → base_link TF
roslaunch dvl_odometry dvl_odometry.launch mode:=dvl_fused publish_tf:=true
# 终端二：controller:=policy 同样支持这组参数
roslaunch vuram_control tracking_deploy.launch controller:=pd odom_source:=dvl start_dvl:=false save_data:=false
```

`odom_topic` 和 `viz_frame_id` 可显式覆盖；话题须为 `nav_msgs/Odometry`，
内置驱动的 `odom_frame` 同步使用 `viz_frame_id`。外部驱动也应提供一致的世界帧、
TF 及标准 `/dvl/connected`、`/dvl/resetting`、`/dvl/velocity_valid`、`/dvl/velocity`
话题；使用设备 DR 的模式还需 `/dvl/dr_valid`、`/dvl/dead_reckoning`。
`dvl_fused` 还须发布锁存的 `/dvl/angular_velocity_valid` 状态。
外部启动的 `mode` 应与控制 launch 的 `dvl_mode` 一致。
当前 MAVROS/DVL 均使用机体系速度，保持
`twist_in_world:=false`。DVL 模式关闭 RViz 的 `map → base_link` 广播，使用 DVL
发布的 `odom → base_link`，避免同一机器人出现两个 TF 父帧。
切换只影响机载控制器读取的里程计及显示，不会自动向飞控 EKF 注入 DVL。
飞控连接、解锁、MANUAL 和桥接使能条件仍需满足。
保存的 H5 属性还记录 `odom_source`、`dvl_mode` 及 `angular_velocity_source`，
其中 `dvl_dr_quaternion_difference_lowpass` 表示姿态差分滤波得到的角速度。

公共模块按用途放在 `scripts/` 下，各目录都是可导入的 Python 包：

| 目录 | 用途 |
| --- | --- |
| `trajectory/` | 固定水平 figure8 和原有参考轨迹生成 |
| `visualization/` | 参考轨迹与实际轨迹的 RViz 标记 |
| `data_collection/` | 训练数据协议、圈内记录、后台原子 H5 保存、独立 LAN 同步入口 |
| `control/` | PD 算法与入口、公共跟踪流程、状态与观测编码、推力接口及控制保护 |
| `utils/` | 坐标和四元数等公共数学工具 |
| `vuram_policy/` | 策略推理、后台加载与策略入口 |

两种控制器的 LAN 模式都启动 `data_collection/lan_sync_node.py`。
公共模块直接从上表对应的 Python 包导入。

`tracking_deploy.launch` 包含 `AUV_ctrl_6dof.launch`，
由它统一启动 MAVROS、六自由度桥接、选定的 DVL 栈及公共遥测配置节点
`control/mavros_telemetry_node.py`。沿用原有部署命令即可，单独运行其中一个入口，
无需再额外启动一份基础 launch。部署入口不会额外启动基础 launch 的边界显示。

`mavros_telemetry_rate`（默认 20 Hz）、`message_interval_service` 和
`configure_mavros_rates` 统一在 `AUV_ctrl_6dof.launch` 配置，策略和 PD 节点不再
发送设置频率的请求。公共节点等待桥接 ready 和 MAVROS 参数表同步，再请求
`RAW_IMU`（27）、`ATTITUDE_QUATERNION`（31）和 `LOCAL_POSITION_NED`（32），
自身不发布控制命令。ArduSub 的 RAW_IMU 为 MAVROS 的 `/mavros/imu/data` 补充
真实加速度；仅提高姿态消息频率不能使加速度变为有效。
默认在使用 MAVROS 定位时启用，两种 DVL 模式不需要该节点。
修改此基础 launch 的默认遥测频率即可同时作用于两种控制器；直接运行基础入口
时也可使用 `mavros_telemetry_rate:=30.0` 覆盖。

控制器仍独立检查实际消息频率、新鲜度和飞控状态，`check_mavros_imu` 仅控制
是否额外检查 IMU 流，默认根据定位源选择，与公共节点的频率请求开关分开。
公共参数同步/遥测请求函数位于 `control/mavros_startup.py`。

使用 SITL/MAVProxy 时，两种控制器都需要关闭 MAVProxy 的周期性频率覆盖。
MAVProxy 默认每 15 秒请求一次全部消息流为 4 Hz，可能将 launch 已请求的
20 Hz 定位流降至 4 Hz；250 ms 的收包间隔会触发默认 200 ms 里程计超时保护。
启动 SITL 时传入：

```bash
sim_vehicle.py -v ArduSub -l 31.284730,121.211700,0,0 --console \
  --mavproxy-args="--streamrate=-1"
```

已有 SITL 可在负责转发的 **MAVProxy 命令终端**（不是 Bash 或图形状态窗口）执行：

```text
set streamrate -1
set streamrate
```

第二行用于确认当前值为 `-1`。然后重新启动
`roslaunch vuram_control tracking_deploy.launch controller:=pd`（或 `controller:=policy`），
让公共遥测节点重新请求 20 Hz。`-1` 只关闭 MAVProxy 的频率设置，不关闭消息转发，
也不会自动恢复已被降至 4 Hz 的消息频率；每次重启 MAVProxy 均需保留该启动参数。
仅调高飞控 `SRx_*` 参数仍可能被覆盖，增大 `odom_timeout` 也不能恢复定位更新频率。

超时报错中的 `receive/source` 平均频率与 `max_gap` 统计截至最后一次收到的消息，
当前尚未结束的收包空窗单独显示为 `receive_age`。因此 `receive=20Hz`、
`max_gap=0.05s` 与 `receive_age=0.206s` 可以同时出现，不代表超时保护误报。

PD 的输出与策略相同，均为归一化机体系五轴力/力矩 `[X,Y,Z,K,N]`，
沿用六自由度通道映射。位置和速度误差在当前机体系计算；姿态跟踪控制
roll、yaw 两轴。通过 `pd_gains` 参数加载自己的增益文件：

```bash
roslaunch vuram_control tracking_deploy.launch controller:=pd \
  pd_gains:=$HOME/robot_config/pd_gains.yaml \
  episode_len_s:=30.0 ref_speed:=0.5 figure8_ratio:=0.6
```

默认增益见 [`config/pd_gains.yaml`](../config/pd_gains.yaml)，数值来自训练侧
PD 的有效质量和惯量换算，需按目标机器人调试。`kp_xyz`、`kd_xyz` 是 XYZ
三轴物理增益，单位分别为 N/m、N/(m/s)；`kp_att`、`kd_att` 是 roll/yaw
两轴增益，单位分别为 Nm/rad、Nm/(rad/s)。命令按车辆推力分配配置归一化并限幅。
PD 保存的数据注明控制器类型及增益；六路推力仍为名义模型估计。

两种控制器都通过 `learning_root`（默认 `~/mujoco_auv_env`）读取兼容的
`auv_learning` 公共模块及 `config/env_config.yaml`、`config/task_config.yaml`。
PD 不加载策略快照、不进行神经网络推理；训练侧公共奖励模块会间接导入
Torch，因此仍需安装训练工程的相关依赖。即使关闭保存，车辆配置与推力分配器
仍用于命令归一化。控制期间不启动 MuJoCo。外部目标点规划使用
`roslaunch vuram_planning goal_deploy.launch controller:=pd` 或 `controller:=policy`。

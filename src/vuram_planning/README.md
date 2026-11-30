# RViz 目标点规划与轨迹跟踪

`goal_deploy.launch` 用 `controller:=policy`（默认）或 `controller:=pd` 选择控制器，
复用 `vuram_control/tracking_deploy.launch` 的飞控、六自由度桥接、定位、遥测、
控制保护和 RViz。只需启动一个部署入口。

```bash
# PD 控制，不需要策略模型
roslaunch vuram_planning goal_deploy.launch controller:=pd
# 策略控制，从 model_root/latest.json 加载初始策略
roslaunch vuram_planning goal_deploy.launch controller:=policy
```

飞控连接、桥接 ready/使能、MANUAL、手动解锁及连续有效里程计均满足后，
控制器才开始输出。在 RViz 工具栏选择 **2D Nav Goal**，在目标位置单击并拖拽释放。
规划器从当前实测位置和速度生成三次 Hermite 平滑轨迹，深度取收到目标时的当前 z；
参考航向沿轨迹切线变化。到达终点后持续发布固定终点、零速度参考，控制器保持终点。
再次选点会从当时的实测状态重新规划。尚未选点时保持首条里程计的位置和姿态。

规划参数在本包 `launch/goal_deploy.launch` 中维护：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `desired_speed` | `0.3` | 规划时长约为距离除以此速度，单位 m/s |
| `publish_rate` | `20.0` | 参考发布率，Hz |
| `min_duration` / `max_duration` | `0.5` / `180.0` | 规划时长范围，秒 |
| `hold_dist` | `0.05` | 近距离保持阈值，米 |
| `goal_topic` | `/move_base_simple/goal` | RViz 目标话题，`PoseStamped` |
| `ref_topic` | `/planning/reference_odom` | 参考话题，`Odometry` |
| `viz_topic` | `/planning/path_array` | 规划路径及终点标记 |

`desired_speed` 用于估算时长；三次曲线的瞬时峰值速度与该值不同。
目标消息的 `header.frame_id` 必须与 `viz_frame_id` 一致；默认 MAVROS 使用 `map`，
DVL 使用 `odom`。参考位置、姿态、线速度均表达在这个世界坐标系下。
`twist_in_world` 则描述输入车辆里程计的速度坐标系，规划器与控制器同步使用该参数。
自定义话题或坐标系时，同步修改 RViz 中 SetGoal 的 Topic、Marker Topic 和 Fixed Frame。

控制器专有参数继续在 `vuram_control/launch/policy_deploy.launch` 和
`pd_deploy.launch` 维护，可由目标点入口传入：

```bash
roslaunch vuram_planning goal_deploy.launch controller:=pd \
  pd_gains:=$HOME/robot_config/pd_gains.yaml desired_speed:=0.4

roslaunch vuram_planning goal_deploy.launch controller:=policy \
  model_root:=$HOME/mujoco_auv_env/data/vnd/models

roslaunch vuram_planning goal_deploy.launch controller:=policy \
  model_dir:=$HOME/mujoco_auv_env/data/vnd/models/policy_v000012 save_data:=false
```

`model_dir` 非空时选择固定快照；为空时从 `model_root/latest.json` 加载。
目标点跟踪在启动时加载、校验并预热策略，整个 launch 期间保持该版本。
LAN 模式仍可下载本地模型缓存，新的策略在下次启动目标点跟踪时加载。
两种控制器都需要 `learning_root`（默认 `~/mujoco_auv_env`）中的 `auv_learning`
及车辆配置；PD 使用同一推力归一化口径。

定位及控制保护参数沿用 `vuram_control/launch/tracking_deploy.launch`。
`odom_source:=dvl` 读取 `/dvl/odom`；`start_dvl` 默认 `false`，复用外部已启动的 DVL。
如需同时启动驱动和融合：

```bash
roslaunch vuram_planning goal_deploy.launch controller:=pd \
  odom_source:=dvl start_dvl:=true dvl_ip:=192.168.1.95 dvl_mode:=dvl_fused
```

参考超过 `ref_timeout`（默认 0.5 秒）未更新、参考坐标系/数值无效或失去定位、
控制条件时回中并停止本次跟踪。规划器和控制器均为 required 节点。

本入口默认 `save_data:=false`，用于连续目标点跟踪；设置为 `true` 会在输出控制前报错。
按圈保存训练用 H5 使用 `vuram_control/tracking_deploy.launch` 的 figure8 采集模式。

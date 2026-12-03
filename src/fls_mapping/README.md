# 前视声呐二维占据建图

ROS1 Noetic 包。地图以里程计坐标系为固定参考，窗口默认至少 24 × 24 m，分辨率 0.1 m。窗口随声呐量程扩展，在常用的 15 m 和 30 m 模式下覆盖完整视场，单边最多 1024 格。发布 `/fls_mapping/occupancy`（`nav_msgs/OccupancyGrid`），空闲为 0，占据为 100，观测不足为 -1。`/fls_mapping/diagnostics` 提供丢帧原因及最近 200 个有效帧的延迟 P95，分别按图像接收、开始融合、图像消息头时间戳计时。

默认预处理直接调用 `fls_detector` 的 `preprocess_raw`，使用 3 × 3 中值去噪。建图配置默认关闭逐距离行背景减法以保留宽面回波，也可通过 `config_file:=` 使用开启该选项的 YAML。去噪后沿各波束估计局部背景、取最近可信回波。

每个栅格在一帧中只计入一次证据。存在可信回波时，回波形成占据证据，相邻波束支持的回波前方可累积空闲证据。连续 6 帧被无回波波束扫到的格子可标为空闲，射线延伸到设置量程和实际采样上限中较近的位置。`fusion.no_return_confirm_frames` 可调整帧数。无效波束及紧邻有回波的无回波波束不延伸空闲射线。新观测中被遮挡或在视场外的格子不产生新的空闲证据，过去的观测会过期。

建图使用声呐中平面近似投影。深度变化超过设定带宽、定位跳变或输入超时会清除地图。位姿通过 ping 前后两条里程计进行插值，跨度默认限为 0.30 s，历史录包为 0.45 s，可通过 `max_pose_gap:=` 调整。该图供近似定深的环境观察。

## 构建

```bash
cd ~/ardupilot_ws
source /opt/ros/noetic/setup.bash
catkin_make -j4 '-DCATKIN_WHITELIST_PACKAGES=dvl_odometry;fls_detector;fls_mapping;sub_planning'
source devel/setup.bash
```

使用全量构建的工作区可沿用其构建方式。上面的命令保留本项目原有的 DVL 构建项。

## 跟踪仿真中并行建图

先启动 ArduSub SITL，再在另一个终端运行跟踪仿真入口的副本。原窗口会同时显示目标跟踪信息和 `Sonar Occupancy Map`。建图订阅仿真的原始声呐图和里程计，规划与控制继续使用各自原有的话题。

```bash
sim_vehicle.py -v ArduSub -l 31.284730,121.211700,0,0 --console
```

```bash
source ~/ardupilot_ws/devel/setup.bash
roslaunch sub_planning target_tracking_simulation_mapping.launch method:=proposed
```

默认的 `proposed` 和 `b2_ce_nmpc` 使用 raytrace 声呐建图。纯方位的 `b1_bearing_only`、旧版 `legacy` 声呐或 `forward_sonar:=false` 沿用各自原有的显示和跟踪流程。可用 `sonar_mapping:=false` 关闭建图。需要单独调建图参数时使用 `mapping_config:=/path/to/mapping.yaml`。

自动启动节点会等飞控回报 `GUIDED` 模式后再请求解锁。定位尚未就绪时，节点会在启动超时范围内重试切换。

## 独立建图仿真

在各自的终端启动 SITL 和 RViz 建图入口。默认场景在初始艇位北侧放置一道墙和两个窄障碍，用于观察回波、空闲区和遮挡。已有 MAVROS 时用 `start_mavros:=false`。测量建图延迟时，可在 SITL 命令末尾追加 `--mavproxy-args="--streamrate=30"`，使建图节点更快收到用于位姿插值的后一个样本。

```bash
sim_vehicle.py -v ArduSub -l 31.284730,121.211700,0,0 --console
```

```bash
source ~/ardupilot_ws/devel/setup.bash
roslaunch sub_planning forward_sonar_mapping.launch
```

如已有自定义仿真场景，可用 `test_scene:=false sonar_config:=/path/to/config.yaml`。无桌面运行加 `show_rviz:=false`。

## 历史声呐录包

分别在独立终端运行以下三组命令。两份历史包都提供原始图像与 MAVROS 里程计。默认历史参数是 494 × 256、约 10 m，以及零安装偏移。可通过 `geometry_file`、`sensor_xyz` 和 `sensor_rpy_deg` 替换。

```bash
source ~/ardupilot_ws/devel/setup.bash
roscore
```

```bash
source ~/ardupilot_ws/devel/setup.bash
rosparam set /use_sim_time true
roslaunch sub_planning forward_sonar_mapping.launch source:=bag
```

```bash
source ~/ardupilot_ws/devel/setup.bash
rosbag play --clock ~/ardupilot_ws/bagfiles/experiment/xiawu/proposed_real_ts_nvidia_desktop_20260914_145352.bag \
  --topics /forward_sonar/image_raw /mavros/local_position/odom
```

需要复测里程计间断时可将录包替换为同目录的 `…_144517.bag`。这两份录包含近似声呐几何，适合回放检查回波结构和滚动融合。用独立 ROS master 回放可避免与在线节点评估共用仿真时钟。

## 在线声呐

通过 `source:=live` 使用已启动的真实驱动和定位节点。要求逐 ping `/forward_sonar/metadata` 以及标定后的 `base_link → sonar_frame` TF。首次上艇时用左右各放置一个已知位置的反射体核对方向，必要时设 `bearing_sign:=-1`。切到 DVL 时给出 `odom_topic:=/dvl/odom map_frame:=odom`，并使用定位源发布的 TF。

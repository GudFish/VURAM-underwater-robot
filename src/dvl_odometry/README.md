# Water Linked DVL A50：速度驱动与三种里程计

ROS1 Noetic / Python 3。默认连接 `192.168.1.95:16171`，每套 launch 仅建立一个 TCP 连接。

## 设备能力与频率

依据 [A50 TCP JSON 协议](https://docs.waterlinked.com/dvl/dvl-json-protocol/)：

- 对底速度 `velocity` 每次计算完成即输出，随离底高度自适应，约 **2–15 Hz**；配置中没有设置输出 Hz 的字段。
- `trigger_ping` 可用于声学同步（关闭自动声学后软件触发），受实际测量周期和最多 15 条排队限制，不保证任意指定 Hz。本包保留正常自动测量，不将 ROS 频率参数下发为硬件触发。
- 内置 `position_local` 预计 **5 Hz**。它的字段包含位置和姿态，没有线速度或角速度字段；直接里程计的线速度取独立速度报告。
- [A50 不输出原始 IMU](https://docs.waterlinked.com/dvl/overview/)，但内置里程计提供来自 IMU/AHRS 的姿态角。其航向相对启动/重置时刻，存在漂移，不是绝对罗盘航向。[内置航位推算说明](https://docs.waterlinked.com/dvl/dead-reckoning/)

`velocity_rate` 是 ROS 有效速度发布**上限**：0 为每个有效量测发布一次；大于 0 时限频。
例如设置 20 Hz、设备实际 2 Hz，仍只发布约 2 Hz，并给出诊断，不补样、不重复旧速度。
低频设置时应相应增大 `vel_timeout`，否则里程计会正确地将间隔过长的速度判为过期。

## 安装与启动

```bash
sudo apt-get install ros-noetic-robot-localization
cd /home/lhy/ardupilot_ws
catkin_make --only-pkg-with-deps dvl_odometry
source devel/setup.bash

# 首次使用：先启动 MAVROS，将已确认的水压计感压口置于水面并标定
rosrun dvl_odometry calibrate_pressure.py --message-id 137
# 默认：DVL 水平/姿态 + 外置压力计垂向融合，20 Hz；需已保存标定及 MAVROS 压力数据
roslaunch dvl_odometry dvl_odometry.launch
# 原生内置里程计，约 5 Hz
roslaunch dvl_odometry dvl_odometry.launch mode:=dvl_raw
# MAVROS IMU + DVL 速度 EKF，20 Hz；需另行启动 MAVROS
roslaunch dvl_odometry dvl_odometry.launch mode:=mavros_fused
```

| mode | 输入/算法 | 发布行为 |
|---|---|---|
| `dvl_raw` | 内置位置、姿态直接转换；线速度取新鲜 DVL 速度 | 每份有效 DR 发布一次，约 5 Hz；忽略 `odom_rate` |
| `dvl_fused`（默认） | DR 水平位置/姿态 + 速度外推；压力深度独立约束 z；相邻 DR 姿态估计体角速度 | `odom_rate>5` 时定频预测；`odom_rate<=5` 时仅对 DR 限频 |
| `mavros_fused` | `robot_localization` EKF，DVL 三轴速度 + MAVROS 姿态/角速度/加速度 | 固定 20 Hz；不融合相关的 DVL 内置位姿 |

`dvl_fused` 默认启用压力深度输入；必须先保存水面压力标定，没有健康压力数据时等待。
如需完全保留原先的 DVL 三轴行为，可设置 `depth_source:=none`。
DVL 水平外推的高频帧会短时保持最近有效速度，不能观测量测间隔内的真实加速。
20 Hz 发布率不等于 20 Hz 声学量测率。协方差按速度、姿态误差和过程噪声传播，同一速度样本的不确定度不因提高发布率而虚假缩小。

`policy_deploy.launch` 和 `pd_deploy.launch` 在 `odom_source:=dvl` 时也默认
使用 `dvl_fused`。需要飞控 IMU 融合时显式设置 `dvl_mode:=mavros_fused`。

四个现有入口 `AUV_ctrl_custom.launch`、`AUV_ctrl_6dof.launch`、`AUV_ctrl_thruster.launch`、
`policy_goal_deploy.launch` 均支持 `dvl_mode`、`dvl_odom_rate`，例如：

```bash
roslaunch vuram_control AUV_ctrl_custom.launch odom_source:=dvl dvl_mode:=mavros_fused
# 仅增加 DVL 话题，保留原有 MAVROS TF：
roslaunch vuram_control AUV_ctrl_custom.launch use_dvl:=true dvl_mode:=dvl_raw
```

## 数据、坐标与时间

| 话题 | 类型 | 内容 |
|---|---|---|
| `/dvl/odom` | `nav_msgs/Odometry` | 所选模式的位姿、机体速度和协方差 |
| `/dvl/velocity` | `geometry_msgs/TwistWithCovarianceStamped` | **ROS FLU** 机体线速度，frame=`base_link` |
| `/dvl/velocity_raw` | 同上 | 原始设备 FRD 速度，frame=`dvl_link`，与转换后速度同步限频 |
| `/dvl/dead_reckoning` | `geometry_msgs/PoseWithCovarianceStamped` | 有效内置位姿，ROS 轴约定，约 5 Hz |
| `/dvl/velocity_valid`、`/dvl/dr_valid` | `std_msgs/Bool` | 有效性（含断连/超时），锁存；true 不是新量测 |
| `/dvl/pressure` | `sensor_msgs/FluidPressure` | 所选 MAVLink 压力实例的绝对压力，Pa；仅压力桥启用时发布 |
| `/dvl/depth_valid` | `std_msgs/Bool` | 深度观测是否新鲜；false 不代表估计深度为零 |
| `/dvl/angular_velocity_valid` | `std_msgs/Bool` | 仅 `dvl_fused`：角速度估计有效性，锁存；未知、重置、跳变或过期为 false |
| `/dvl/altitude` | `sensor_msgs/Range` | 对底高度，m |
| `/dvl/fom` | `std_msgs/Float32` | 速度优度，m/s |
| `/dvl/connected`、`/dvl/resetting` | `std_msgs/Bool` | 连接/重置状态，锁存 |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 实际量测频率、发布上限、新鲜度、预测/惯性降级状态 |

**迁移注意：旧版 `/dvl/velocity` 是 FRD；现在该话题是 FLU，原有 FRD 使用者应改订阅 `/dvl/velocity_raw`。**
不发布无效/非有限速度；`velocity_water` 为对水速度，不作为对底量测送入估计器。
未知角速度、失效速度使用大方差，不能把零值理解为确定静止。

`dvl_fused` 的 `/dvl/odom` 状态具体为：

| 字段 | 表达/单位 | 来源 |
|---|---|---|
| `pose.pose.position.x/y` | 局部 `odom`，m | 内置 DR 水平位置校正，加上有效 DVL 速度的分段积分 |
| `pose.pose.position.z` | 向上为正，m | 默认独立压力深度滤波；`depth_source=none` 才使用 DR z 锚点 |
| `pose.pose.orientation` | `base_link` 相对 `odom` 的四元数，ROS 字段顺序 `x,y,z,w` | 最近有效 DR 姿态，预测帧保持，不额外外推姿态 |
| `twist.twist.linear` | 当前 FLU 机体系，m/s | 保留 DVL 世界水平速度，将世界垂向分量替换为深度滤波速度，再转回机体系 |
| `twist.twist.angular` | 当前 FLU 机体系，rad/s | 连续有效 DR 四元数的相对旋转/时间间隔，经低通得到的近似值 |
| `pose.covariance` / `twist.covariance` | 6×6，行优先 | 量测协方差、传播误差和角速度估计不确定度 |

控制器再将这份里程计组成 `[v_body(3), omega_body(3), quat_wxyz(4), pos_world(3)]`
的 13 维状态；ROS 消息中的四元数字段顺序与控制状态数组不同。

角速度估计只在新 DR 到达时更新，约 5 Hz，20 Hz 发布帧保持最近有效估计。
使用四元数最短相对旋转，避免直接差分欧拉角跨 ±π 时产生虚假尖峰；
低通参数 `angular_filter_tau` 默认 0.2 秒。第一帧没有相邻量测，角速度未知；
重置、非递增时间戳、间隔超过 `angular_timeout` 或角速度超过
`angular_max_rate` 时也清除估计，输出零并使用大角速度协方差，等待新有效量测。
该估计是报告间隔内的平均旋转速度，受姿态噪声、接收时间抖动和滤波延迟影响，
不等同于设备原始陀螺，不能恢复约 5 Hz DR 之间的快速运动。
`policy_deploy.launch` 与 `pd_deploy.launch` 在 `dvl_fused` 下等待
`/dvl/angular_velocity_valid=true` 才开始跟踪；运行中变 false 会回中停采，
不会将未知角速度的零值当作实测静止。外部启动 DVL 时也须提供该话题。
`dvl_raw` 不增加这项估计，角速度保持未知零值和大协方差；
`mavros_fused` 的角速度仍来自 MAVROS IMU。

A50 FRD → ROS FLU：位置/速度 `(x,-y,-z)`，姿态 `(roll,-pitch,-yaw)`，协方差 `S C Sᵀ`，`S=diag(1,-1,-1)`。
安装航向偏置由 DVL 的 `mounting_rotation_offset` 对齐车体；主机不再施加该航向旋转，但 FRD→FLU 转换始终执行。
**默认 DVL 输出轴已对齐车体，DVL 测量原点与 base_link 重合**；未补偿非零安装杆臂或任意安装倾角，实际安装须校准或增加外参处理。
直接/DVL 融合的 `odom` 方向由 DVL 重置时刻定义；MAVROS 模式的 `odom` 原点为滤波启动位置，方向遵循 MAVROS ENU，不保证切换模式后沿用同一参考系。

DVL 消息使用主机接收时间，不假定设备时钟同步；设备 `time_of_validity` 保留在诊断中。
MAVROS 保留自身消息时间戳，不进行第二次 ENU/FLU 转换。真实系统应保证主机和 MAVROS 时间一致，网络/处理延时仍影响融合精度。
IMU 允许最多 `imu_future_tolerance`（默认 0.02 秒）的轻微时间戳超前，
接收校验、初始化、运行保护和恢复均使用同一容差；仍保留源时间戳交给 EKF，
不改写为接收时间。超过容差的未来包仍丢弃，DVL 速度的时间校验不受此参数影响。

## 初始化、失锁、重置和 TF

- DVL 两种模式等待有效内置位姿；`dvl_fused` 开启压力深度观测时加载已保存标定并等待首份有效深度。MAVROS 模式等待新鲜 IMU 和首次有效 DVL 速度，初始化前不发布全零里程计。
- DVL 融合在速度/姿态失效后停止水平外推，持有最后预测水平位置并增长不确定度；仍接受新内置位姿校正。压力数据可继续校正 z；深度、速度均过期时垂向也持位。直接模式无新量测即无新输出。
- MAVROS 模式 DVL 失锁/断连后继续用 IMU 进行惯性推算，仍输出 20 Hz 并发出 WARN；位置误差会随惯性偏置、姿态误差和时间累积，没有绝对位置校正。恢复 DVL 后恢复速度校正，不清零位置。
- MAVROS IMU 也失效时暂停公共 odom 和 TF。恢复时将 EKF 重新置于最后公开位姿、增加位置不确定度，速度重新估计；缺失区间不补积分，内部隐藏预测不会被直接公开。
- 单条 IMU 坏包或超出容差的时间戳异常会被丢弃；最近健康 IMU 尚未超过 `imu_timeout` 时继续正常输出，不因孤立坏包反复重置 EKF。连续无健康输入、最近健康时间戳过期超过默认 0.5 秒仍暂停。拒绝日志显示 `header_age`（正值为延迟、负值为超前）、`last_good_age` 和 `future_tolerance`，用于区分频率不足与时钟问题。
- `/mavros/imu/data` 必须包含有效姿态、角速度、加速度，frame 须为配置的 `robot_frame`。EKF 移除重力；输入协方差设有保守下限（姿态 0.03 rad、角速度 0.01 rad/s、加速度 0.1 m/s²）。航向是否受罗盘约束由 ArduSub AHRS/EKF 配置决定，本包不重复融合 `compass_hdg`。
- ArduSub 的 `RAW_IMU`（27）为 MAVROS 提供加速度，只有姿态（31）和位置（32）不足以得到完整 IMU。`AUV_ctrl_6dof.launch` 的公共遥测节点会同时请求这三个流。若日志提示 `unavailable linear_acceleration_covariance`，检查 `/mavros/imu/data_raw` 是否持续发布，以及 `imu/data` 的加速度协方差首项是否为 -1；不可将缺失加速度的零值伪装成有效量测。独立启动 DVL 融合时需由自己的飞控链路配置这些流。

| 服务 | 类型 | 行为 |
|---|---|---|
| `/dvl_odometry/reset` | `std_srvs/Trigger` | DVL 模式重置设备/预测；压力模式保留水面压力和真实水深；MAVROS 模式清零滤波位置、保留 ENU 姿态 |
| `/dvl_driver/reset_dead_reckoning` | `std_srvs/Trigger` | 底层设备重置，不用于 MAVROS 滤波位置复位 |
| `/dvl_odometry/calibrate_gyro` | `std_srvs/Trigger` | 标定 A50 陀螺；设备须静止，最多等待 20 s |

DVL 模式首次连接默认 reset 一次；重连不自动 reset。ACK 后丢弃至少 0.1 s 报告以等待硬件清零，不立即发布虚构零位姿。
显式 reset 会改变局部参考系并使位置跳变；运行中的下游控制/滤波须相应处理。
TF 默认 `publish_tf=false`；打开后仅所选模式广播 `odom→base_link`，EKF 内部 TF 始终关闭。
使用 `odom_source:=dvl` 的上层入口会关闭原有 MAVROS 定位 TF，避免双父节点。

## 压力深度与独立垂向融合

旧实现每份约 5 Hz 的 DR 都重设三轴位置，速度积分仅发生在报告间隔内。
若设备内置 z 仅变化 0.2 m，20 Hz 外推不会累积成真实的 1–2 m 下潜。
代码检查可确认这个约束，但不能据此判断真机错误究竟来自声学失锁、安装或设备 DR；
也应检查 `publish_z` 是否为 true，以及 `/dvl/dead_reckoning` 与 `/dvl/velocity` 的原始变化。

现在使用 `d = (P-P0)/(water_density*gravity)`，压力 P、P0 均为 **Pa**，深度 d 向下为正，
`odom.z=-d`。例如淡水表面压力 100000 Pa，下潜 2 m 后约 119613.3 Pa，对应 z≈-2 m。
默认淡水密度 1000 kg/m³，海水可设 1025；重力默认 9.80665 m/s²。

垂向维护独立的 `[z, vz]` 卡尔曼滤波器，用新压力观测校正位置，用旋转到世界系的 DVL
垂向速度校正速度，20 Hz 进行常速度预测；**DR 的 z 不再覆盖此滤波状态**。
`depth_velocity_std` 默认 0.3 m/s 下限，避免质量较差的 DVL 垂向速度压过压力观测；
`depth_std` 默认 0.03 m 下限，`depth_process_noise` 默认 0.1 m²/s³，均可按实测调参。
姿态和水平位置仍来自原有 DVL 链路；两个局部参考系应保持 z 向上，通常在水平姿态下 reset DVL。

**先确认外置水压计实例，不要直接认定 `/mavros/imu/static_pressure` 就是水压。**
[MAVROS 1.20.1 的 IMU 插件](https://github.com/mavlink/mavros/blob/1.20.1/mavros/src/plugins/imu.cpp)
把第一路 `SCALED_PRESSURE` 的 hPa 转成 Pa 发布；
[ArduPilot 的压力发送实现](https://github.com/ArduPilot/ardupilot/blob/master/libraries/GCS_MAVLink/GCS_Common.cpp)
分别用消息 **29、137、143** 发送压力实例 **0、1、2**。
默认选择消息 137（实例 1），这是可修改的默认值，不是自动探测外置传感器。
新压力桥只订阅现有 MAVROS 的 `/mavlink/from`，按 system/component/id 和 CRC 状态筛选，
无需建立第二条飞控连接；hPa→Pa 只执行一次。默认请求该消息 10 Hz，实际 Hz 见诊断。

```bash
# 需要另行启动 MAVROS；仅当已确认实例 1 是外置水压计时使用消息 137：
roslaunch dvl_odometry dvl_odometry.launch mode:=dvl_fused pressure_message_id:=137
# 如果外置水压来自实例 2，改用 143：
roslaunch dvl_odometry dvl_odometry.launch mode:=dvl_fused pressure_message_id:=143
# 已有经确认的 FluidPressure（Pa）话题，跳过原始 MAVLink 压力桥：
roslaunch dvl_odometry dvl_odometry.launch pressure_input:=topic depth_topic:=/my/water_pressure
# 也可改用飞控已计算的相对高度或局部位置 z（向上为正，不再取反）：
roslaunch dvl_odometry dvl_odometry.launch depth_source:=relative_alt
roslaunch dvl_odometry dvl_odometry.launch depth_source:=local_odom
# 完全使用旧 DVL 三轴估计，不依赖压力/飞控高度：
roslaunch dvl_odometry dvl_odometry.launch depth_source:=none
```

### 手动水面标定与保存

**里程计启动时不再自动标定。** 默认从 `config/pressure_calibration.yaml` 读取已保存的水面压力 P0。
仓库中的文件是 `surface_pressure: null` 的未标定模板，不是实测值；首次使用须先标定。
文件缺失、未标定或无效时，压力融合节点会报错并退出，不会把水下压力误设为水面。
`dvl_raw`、`mavros_fused`、`depth_source:=none` 和其他飞控高度输入不要求此文件。

先启动 MAVROS，**将所选水压传感器的感压口置于水面并保持稳定**，然后手动执行：

```bash
source ~/ardupilot_ws/devel/setup.bash
# 已确认外置水压计使用 MAVLink 137 时；不需要启动 DVL 或里程计：
rosrun dvl_odometry calibrate_pressure.py --message-id 137
# 如果外置水压计使用 143：
rosrun dvl_odometry calibrate_pressure.py --message-id 143
# 或直接采样已确认的 FluidPressure 话题（单位必须为 Pa）：
rosrun dvl_odometry calibrate_pressure.py --input topic --pressure-topic /my/water_pressure
```

默认采集 100 份新鲜、连续的样本并取平均值；请求遥测 10 Hz 时约需 10 秒，总超时 60 秒。
重复、过期、未来时间戳及非法数值不计入；样本间隔超过 1 秒时清空未完成的窗口。
标准差超过默认 100 Pa 时拒绝保存，避免在波动较大或持续下潜时生成基准。
可通过 `--samples`、`--timeout`、`--max-gap`、`--max-std` 调整。
仅 MAVLink 输入会请求消息频率，可用 `--no-request-rate` 关闭。
脚本无法从稳定压力判断机器人是否在水面，也无法自动识别外置传感器，须人工保证采样位置和实例正确。

标定成功后脚本退出并覆盖同一配置文件，记录 `surface_pressure`（Pa）、
`surface_pressure_variance`（Pa²）、采样数量、标准差、UTC 时间和输入来源。
采用临时文件加原子替换；采样失败、超时或保存失败时保留旧文件。
这只标定深度换算使用的水面参考，不会修改飞控参数或压力传感器固件。

随后正常启动，即使此时机器人已在水下，也会使用保存的水面基准：

```bash
roslaunch dvl_odometry dvl_odometry.launch mode:=dvl_fused pressure_message_id:=137
```

标定和运行必须使用同一压力传感器、同一单位。默认文件位于 ROS 当前解析到的 `dvl_odometry`
包的 `config` 下；`devel` 与 `install` 环境可能解析到不同目录。
安装时不复制未标定模板，首次标定会生成文件，后续安装也不会覆盖安装目录内的实测文件。
可显式指定固定路径：

```bash
rosrun dvl_odometry calibrate_pressure.py --message-id 137 \
  --output /home/lhy/ardupilot_ws/src/dvl_odometry/config/pressure_calibration.yaml
roslaunch dvl_odometry dvl_odometry.launch pressure_message_id:=137 \
  pressure_calibration_file:=/home/lhy/ardupilot_ws/src/dvl_odometry/config/pressure_calibration.yaml
```

`surface_pressure=0` 现在表示读取文件；正数仍可临时覆盖 P0，且不改写文件，
例如 `surface_pressure:=100000` 只是数值示例，须换成实测值。
旧的 `/dvl_odometry/calibrate_surface` 在线采样服务已移除，改用独立脚本；
重新标定后重启里程计才能加载新文件，运行过程中不会自动更换深度基准。
`/diagnostics` 中 `dvl/depth` 显示当前 P0、压力、配置来源、新鲜度和输入话题。
不需要每次启动都标定；更换传感器、作业地点或气压明显变化时，应回到水面重新标定。
100 Pa 的基准误差约对应 1 cm 淡水深度误差。传感器在水面下 10 cm 处标定会引入约 10 cm 偏差。

DVL reset 保留 P0，默认 `depth_zero_on_start=false`，所以在水下 reset 后 z 仍表示真实水深，
不会变成水面。若需要以每次 DVL 启动/reset 时的深度为局部 z=0，可设 `depth_zero_on_start=true`；
这只改变坐标原点，不修改水面压力。
深度过期时继续有限的 DVL 垂向推算并 WARN，绝不切回错误的 DR z；深度和 DVL 速度都过期后持位、
增大协方差，输出未知垂向速度。坏包不会刷新新鲜度，也不会清掉仍健康的观测。

新增参数（仅 dvl_fused）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `depth_source` / `depth_topic` | `pressure` / 按来源选择 | `pressure`、`relative_alt`、`local_odom`、`local_pose`、`none` |
| `pressure_input` / `mavlink_topic` | `mavlink` / `/mavlink/from` | 另一选项 `topic` 直接读取 FluidPressure |
| `pressure_message_id` | `137` | 29/137/143 对应压力实例 0/1/2 |
| `pressure_sysid` / `pressure_compid` | `1` / `1` | 飞控来源过滤，0 表示不筛该字段 |
| `pressure_rate` / `request_pressure_rate` | `10` / `true` | 请求压力遥测 Hz，需 MAVROS set_message_interval 服务 |
| `pressure_std` | `100` | 压力标准差下限，Pa |
| `pressure_calibration_file` | 包内 `config/pressure_calibration.yaml` | 手动脚本保存的实测水面压力配置；启动只读 |
| `surface_pressure` | `0` | 0 表示读取标定文件；正数为临时水面压力覆盖值，Pa |
| `water_density` | `1000` | kg/m³，可按海水/淡水条件修改 |
| `depth_timeout` / `depth_zero_on_start` | `1.0` / `false` | 深度新鲜度秒数；是否使用局部深度零点 |
| `depth_std` / `depth_velocity_std` / `depth_process_noise` | `0.03` / `0.3` / `0.1` | 垂向滤波位置、速度标准差下限及过程噪声 |

真机验收先观察 `/dvl/pressure`：下潜 1 m 应增加约 9.8 kPa（淡水）。
若几乎不变，应检查压力实例、消息流和传感器，而不是调大 DVL 外推频率。
再检查 `/dvl/odom.pose.pose.position.z` 下潜为负、幅度与压力深度一致，以及
`/dvl/depth_valid` 和压力失效后的诊断。安装高度偏移、密度误差及波浪/气压变化仍影响绝对深度精度。

## 主要 launch 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `mode` | `dvl_fused` | 三种模式之一，非法值启动时报错 |
| `ip` / `port` | `192.168.1.95` / `16171` | TCP 地址 |
| `velocity_rate` | `0` | 有效速度发布上限 Hz；0 为原生事件发布 |
| `odom_rate` | `20` | DVL 融合输出 Hz；直接模式忽略，MAVROS 固定 20 |
| `vel_timeout` / `dr_timeout` / `imu_timeout` | `1.0` / `1.0` / `0.5` | 新鲜度秒数 |
| `angular_filter_tau` | `0.2` | `dvl_fused` 角速度低通时间常数，秒；0 关闭低通 |
| `angular_max_rate` | `3.0` | `dvl_fused` 姿态差分最大可信角速度，rad/s，超过时丢弃估计 |
| `angular_timeout` | `dr_timeout` | `dvl_fused` 相邻 DR 最大间隔和估计有效期，秒；不超过 `dr_timeout` |
| `imu_topic` | `/mavros/imu/data` | 飞控融合姿态及惯性数据 |
| `imu_future_tolerance` | `0.02` | 仅 IMU 允许的最大时间戳超前，秒；0 恢复严格拒绝未来包，不放宽过期限制 |
| `odom_topic` | `/dvl/odom` | 公共里程计话题 |
| `odom_frame` / `robot_frame` / `dvl_frame` | `odom` / `base_link` / `dvl_link` | 帧名称 |
| `publish_tf` / `publish_z` | `false` / `true` | TF、位置 z；publish_z=false 仅将公开位置 z 压零 |
| `reset_on_start` | `true` | 首次连接一次设备 reset |
| `reconnect_min_delay` / `reconnect_max_delay` | `1` / `30` | 单调时钟指数退避，秒 |
| `apply_config` | `false` | 下发声速和安装航向偏置 |
| `speed_of_sound` | `0` | 0 不下发；否则 1000–2000 m/s |
| `mounting_rotation_offset` | `0` | 0–360°，apply_config=true 时也可显式设回 0 |

节点私有参数还包括驱动 `reset_timeout`、`gyro_calib_timeout`、`velocity_fallback_std`、`dr_z_std`、`dr_rp_std`、`dr_yaw_std`，及 DVL 融合 `cov_growth_pos`；见实现中的默认值。
缺失/非法速度协方差以保守的 0.05 m/s 标准差代替，不解释为零误差。
角速度估计参数通过 `dvl_odometry.launch` 设置，或以 DVL 节点私有参数配置。
上层控制 launch 暂不转发这三个参数；需要修改时可先独立启动 DVL，再用
`odom_source:=dvl start_dvl:=false` 启动控制器，并保持两侧 `dvl_mode` 一致。

## 模拟与回归

```bash
# 终端一；MAVROS 模式需 publish_imu=true。不得与真实 MAVROS 同话题同时运行。
roslaunch dvl_odometry dvl_simulator.launch publish_imu:=true
# 终端二
roslaunch dvl_odometry dvl_odometry.launch ip:=127.0.0.1 mode:=mavros_fused
# 现有 TCP 模拟器未提供压力；测试纯 DVL 融合时使用：
roslaunch dvl_odometry dvl_odometry.launch ip:=127.0.0.1 depth_source:=none
rostopic hz /dvl/velocity
rostopic hz /dvl/odom

# 模拟器中的角度/角速度参数采用 rad、rad/s，支持 roll/pitch 和加速度。
# 默认 0.3 m/s、0.1 rad/s 转弯；静止倾斜测试：
roslaunch dvl_odometry dvl_simulator.launch publish_imu:=true speed:=0 yaw_rate:=0 roll:=0.2 pitch:=-0.3
```

TCP 与 IMU 模拟器使用同一个确定性轨迹和时间原点；机体速度与世界位置分开计算，IMU 含正确重力及转弯向心加速度。
默认模拟器按预设轨迹生成数据，不读取 SITL 的位置、姿态或控制指令。将其速度与
SITL 的真实 IMU 融合时，两者可能描述不同运动，无法作为同一机器人的闭环定位验证。
独立融合测试可使用上面的模拟 DVL 和模拟 IMU；此时应使用隔离的 ROS master，
保持 `/mavros/imu/data` 只有模拟器实际发布消息。运行真实 MAVROS 的环境保持
`publish_imu:=false`，不要直接叠加模拟 IMU。
保留无需 rospy 的独立 TCP 程序：`rosrun dvl_odometry dvl_simulator.py`。
模拟器支持 `imu_stamp_offset`（秒，默认 0），只为 IMU 消息头注入时间偏差，
用于隔离回归时间同步边界；不改变模拟运动轨迹。

通过 TCP 发送测试命令，支持 `sim_invalid`、`sim_pause_velocity`、`sim_pause_dr`，参数 `seconds` 默认 2。
`sim_dropout` 断开全部客户端；`sim_malformed` 注入坏 JSON/非法量测。可由第二条连接发命令，不改变运动轨迹：

```bash
printf '%s\n' '{"command":"sim_invalid","parameters":{"seconds":5}}' | nc -q 1 -w 1 127.0.0.1 16171
rosservice call /dvl_simulator/imu_enabled 'data: false'
rosservice call /dvl_simulator/imu_enabled 'data: true'
python3 -m pytest -q src/dvl_odometry/tests
```

回归会启动独立端口的 ROS master、模拟器和真实 EKF，不连接飞控。
真机验收还需在水中检查：实际速度/DR 频率、三轴速度符号、静止重力补偿、安装外参、失锁诊断、恢复底锁及 reset 后参考系变化；模拟测试不能代替水中精度测量。

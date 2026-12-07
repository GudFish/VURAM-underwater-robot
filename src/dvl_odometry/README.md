# Water Linked DVL A50：速度驱动与两种里程计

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
cd /home/lhy/ardupilot_ws
catkin_make --only-pkg-with-deps dvl_odometry
source devel/setup.bash

# 首次使用：先启动 MAVROS，将已确认的水压计感压口置于水面并标定
rosrun dvl_odometry calibrate_pressure.py --message-id 137
# 默认：DVL 水平/姿态 + 外置压力计垂向融合，20 Hz；需已保存标定及 MAVROS 压力数据
roslaunch dvl_odometry dvl_odometry.launch
# 原生内置里程计，约 5 Hz
roslaunch dvl_odometry dvl_odometry.launch mode:=dvl_raw
```

| mode | 输入/算法 | 发布行为 |
|---|---|---|
| `dvl_raw` | 内置位置、姿态直接转换；线速度取新鲜 DVL 速度 | 每份有效 DR 发布一次，约 5 Hz；忽略 `odom_rate` |
| `dvl_fused`（默认） | DR 水平位置/姿态 + 速度外推；压力深度独立约束 z；相邻 DR 姿态估计体角速度 | `odom_rate>5` 时定频预测；`odom_rate<=5` 时仅对 DR 限频 |

`dvl_fused` 默认启用压力深度输入；必须先保存水面压力标定，没有健康压力数据时等待。
如需完全保留原先的 DVL 三轴行为，可设置 `depth_source:=none`。
DVL 水平外推的高频帧会短时保持最近有效速度，不能观测量测间隔内的真实加速。
20 Hz 发布率不等于 20 Hz 声学量测率。协方差按速度、姿态误差和过程噪声传播，同一速度样本的不确定度不因提高发布率而虚假缩小。

`policy_deploy.launch` 和 `pd_deploy.launch` 在 `odom_source:=dvl` 时也默认
使用 `dvl_fused`；也可选择直接输出设备 DR 的 `dvl_raw`。

四个现有入口 `AUV_ctrl_custom.launch`、`AUV_ctrl_6dof.launch`、`AUV_ctrl_thruster.launch`、
`goal_deploy.launch` 均支持 `dvl_mode`、`dvl_odom_rate`，例如：

```bash
roslaunch vuram_control AUV_ctrl_custom.launch odom_source:=dvl dvl_mode:=dvl_fused
# 仅增加 DVL 话题，保留原有 MAVROS TF：
roslaunch vuram_control AUV_ctrl_custom.launch use_dvl:=true dvl_mode:=dvl_raw
```

## 只向 ArduSub 发送 DVL 速度/位姿，由飞控融合

该入口针对已核查的本地 **ArduSub 4.2.0-dev（7088286e）**，与上面的两种 ROS 里程计独立。
链路为：`/dvl/velocity → 速度转发`、`/dvl/dead_reckoning → 位置转发 → /mavlink/to → 飞控 EKF3`。
速度用 `VISION_POSITION_DELTA`（只提供速度观测），位置用 `VISION_POSITION_ESTIMATE`
（NED/FRD，提供 `EK3_SRC1_POSXY=6` 所需的位置观测）。不在主机运行 EKF，也不发布
`/dvl/odom` 或 TF；融合结果由飞控通过 `/mavros/local_position/odom` 返回。

### 启动与 MAVROS 复用

```bash
cd ~/ardupilot_ws
# 已安装 pymavlink 时可跳过；rosdep 对应依赖为 python3-pymavlink-pip
python3 -m pip install --user pymavlink
catkin_make --only-pkg-with-deps dvl_odometry
source devel/setup.bash
# 先用现有机器人入口启动 MAVROS，并确认 /mavros/state 的 connected=true
# 再启动 DVL 速度驱动与转发节点：
roslaunch dvl_odometry dvl_to_mavros.launch ip:=192.168.1.95
# 若现有 DVL 驱动已在发布速度，避免第二条 TCP 连接：
roslaunch dvl_odometry dvl_to_mavros.launch start_driver:=false
```

该 launch 复用 MAVROS 连接，默认 `reset_on_start=true`、`velocity_rate=0`。
只使用速度时可设置 `send_position:=false reset_on_start:=false`，保留现有 DVL 原点。
自定义 MAVROS 命名空间时，按实际 ROS 图设置 `state_topic` 和 `mavlink_topic`；
MAVROS 默认原始发送入口是 **`/mavlink/to`**，不是速度控制 setpoint 话题。
无需启用 APM 默认禁用的 `vision_speed_estimate` 插件。

### 报文、坐标和失效处理

使用 MAVLink 2 `ardupilotmega` 的 `VISION_POSITION_DELTA`（ID **11011**）。
报文内 `position_delta = 当前速度_FRD × Δt`，目标固件立即通过 `position_delta/Δt`
还原机体速度；这只是速度协议适配，**没有累计位置，也没有使用设备原生位置**。
ROS `/dvl/velocity` 已是 FLU，转发时执行 `(vx, vy, vz) → (vx, -vy, -vz)` 得到 FRD。
默认假设设备输出已经对齐车体，保留原驱动对安装航向偏置的处理，不重复施加安装旋转。

`angle_delta` 固定为零。已核查本地目标源码：该字段的派生角速度没有被此机体速度
融合路径使用；转动和安装杆臂的速度补偿使用飞控自身 IMU。该约定限定于已验证版本，
升级飞控后须重新检查 `AP_VisualOdom_Backend`、`writeBodyFrameOdom` 与 `FuseBodyVel`。
[Blue Robotics 原 A50 集成](https://github.com/bluerobotics/ardusub-gitbook/blob/master/developers/dvl-integration.md)
也采用这一增量接口；该旧文档中的 beta 状态与 PID 数值不作为本项目的新配置要求。

仅在 MAVROS 已连接、原始 MAVLink 入口存在订阅者、DVL 已连接、速度有效、
且 `/dvl/resetting=false` 时发送。第一份健康速度只建立时间基准，第二份开始发送。
无效速度、错误 frame、过大的协方差、失锁、断连、重置或长间隔会暂停并清空基准；
恢复后重新等待两份健康速度，不重置飞控位置。重复或倒序的量测被丢弃，不刷新健康时间。
不重发旧速度，不发布补零速度，也不靠定时器伪造量测频率。

协方差采用线速度 3×3 子矩阵，取 `σ = sqrt(最大特征值)` 作为保守标准差。
质量值为 `confidence = 100 × (std_max - max(std_min, σ)) / (std_max - std_min)`；
低于最小噪声的值按最小噪声处理，超过最大噪声则拒绝转发。
目标固件此路径使用 `EK3_VIS_VERR_MIN/MAX` 根据 confidence 插值得到共同的三轴速度噪声，
不是 `VISO_VEL_M_NSE`，也不能传递完整的各轴协方差。因此主机噪声上下限须与飞控一致。

### 位置转发：VISION_POSITION_ESTIMATE

`VISION_POSITION_DELTA` **只提供速度，不提供位置**；`EK3_SRC1_POSXY=6`
（ExternalNav）要求位置观测，否则 EKF 的 `pos_horiz_abs` 永远为 False、飞控
不发布 `LOCAL_POSITION_NED`（表现为 `/mavros/local_position/odom` 无输出、
RViz RobotModel 红色）。因此 `send_position=true`（默认）时，节点还把
`/dvl/dead_reckoning`（A50 原生航位推算位姿）转成 `VISION_POSITION_ESTIMATE`（ID **102**）：

- A50 的 DR 坐标轴随设备启动或复位时的车体姿态确定。首次发送及检测到复位后，节点缓存 `/mavros/imu/data`，用包围 DR 时间戳的两帧四元数插值，匹配同一时刻的姿态，计算 `R_dr→enu = R_body→enu · R_body→drᵀ`，在同一 DR 周期内固定使用这个旋转。DR 先到时只暂存最新一帧，等待匹配 IMU，不拿最新姿态直接代替历史姿态。
- DR 位置、姿态和位置协方差先按该旋转对齐 ENU，再转成 NED/FRD。位置协方差只发送对角线，标准差下限为 `position_std_min`。
- 启动时确认飞控罗盘航向和磁偏角正确，且 DVL 安装方向已对齐车体。节点等待新鲜的飞控姿态后发送位置观测，速度按自己的有效性门控发送。
- 位置发送要求 MAVROS 和 DVL 已连接、`/dvl/dr_valid=true`、DVL 复位已结束。
- DVL 重置时 `reset_counter` 递增，提示 EKF 位置源已重置

**深度注意**：A50 没有压力传感器，DR 的 z 只是垂向速度积分，不可靠。
保持 `EK3_SRC1_POSZ=1`（飞控水压计/Baro）约束深度；不要把 POSZ 设为 6。
原生 DR 的 `(0,0,0)` 是 DVL 最近一次复位的位置。GPS 锚定会把水平位置平移到 GPS 投影所用的原点。

初始对齐不能消除 DVL 内置陀螺在运行中的航向漂移。若 DVL DR 航向逐渐偏离飞控
航向，DR 位置变化方向会与飞控按自身姿态解释的机体速度冲突；GPS 平移锚定也不能
校正这种随时间变化的旋转。不要在运行中直接旋转整条绝对位置来追随飞控航向，
这会绕原点造成位置跳变。诊断时同时记录原始 DR、速度、FC IMU 和融合里程计，
比较同一时刻的方向；仅看 `/mavros/local_position/odom` 无法判定偏差来自哪个输入。

| launch 参数 | 默认 | 含义 |
|---|---|---|
| `send_position` | `true` | false 时只转发速度（旧行为） |
| `pose_topic` / `dr_valid_topic` | `/dvl/dead_reckoning` / `/dvl/dr_valid` | 位置输入与有效性标志 |
| `position_std_min` / `pose_timeout` | `0.2` m / `0.5` s | 位置噪声下限与时间戳最大年龄 |
| `align_dr_frame` | `true` | 对齐原生 DR 坐标轴。只有输入位姿已在真北对齐的 ENU 中时才设为 `false` |
| `attitude_topic` / `attitude_timeout` | `/mavros/imu/data` / `0.3` s | 飞控姿态输入，以及用于插值的 IMU 样本最大年龄 |

### GPS 锚定：GPS 可用时自适应校正位置

EKF3 每个源组的 `POSXY` 只能选一个位置源，不能同时融合 GPS 与 DVL 位置；
`EK3_SRC_OPTIONS` 的 FuseAllVelocities 只对速度生效。因此 `POSXY=6` 时位置会
随 DVL 航位推算缓慢漂离全球坐标。本入口在**主机侧**解决，不做 EKF 源切换：

- GPS 报文直接给出经纬度。换算成本地北东米数时优先用飞控的 `/mavros/global_position/gp_origin`。如果该话题尚无数据，主机把首个通过门限的 GPS 点当作临时 `(N=0,E=0)`。要与飞控的全局坐标一致，仍需确认飞控原点。可用 `rostopic echo -n 1 /mavros/global_position/gp_origin` 查看。
- 定位健康期间，用一阶滤波跟踪 `偏置 = GPS 的北东位置 − 对齐后的 DVL DR 北东位置`，转发 `DVL DR + 偏置`。首次锚定时，偏置长度在 `gps_anchor_max_snap_m` 以内可以直接应用。
- 收到不合格定位、定位时间戳过旧或 GPS 断流超时，立即冻结偏置。恢复时重新等待稳定期，第一帧只建立滤波时间基准，后续才逐帧校正。
- 锚定后的 **DVL 复位**会把上一帧已对齐的 DR 水平位移计入偏置，并递增 `reset_counter`。

质量判据（带迟滞）：`fix_type ≥ gps_min_fix_type`（默认 3）、
`satellites ≥ gps_min_satellites`（默认 10）、`0 < eph ≤ gps_max_hdop×100`
（HDOP×100，默认 1.5），且持续收到新鲜定位 `gps_settle_s`（默认 3 s）后才开始跟踪。
位置偏置只作用于水平轴，深度由飞控水压计约束。

| launch 参数 | 默认 | 含义 |
|---|---|---|
| `gps_anchor` | `true` | false 时退回纯 DVL 位置转发 |
| `gps_topic` / `gp_origin_topic` | `/mavros/gpsstatus/gps1/raw` / `/mavros/global_position/gp_origin` | GPS 质量/位置与局部原点 |
| `gps_min_fix_type` / `gps_min_satellites` / `gps_max_hdop` | `3` / `10` / `1.5` | 质量门限（HDOP×100 比较） |
| `gps_settle_s` / `gps_anchor_tau_s` | `3.0` / `10.0` | 采纳前的稳定时间与偏置收敛时间常数 |
| `gps_fix_timeout_s` | `2.0` | 新鲜 GPS 定位的最大年龄和断流超时，秒 |
| `gps_anchor_max_snap_m` | `2.0` | 首次锚定允许直接吸附的最大偏置 |

`/diagnostics` 的 `dvl/fcu_velocity` 提供 `dr_frame_aligned`、`gps_anchor`（`tracking GPS` /
`frozen` / `settling` / `waiting…`）、`gps_offset_n`、`gps_offset_e` 和 `gps_anchor_updates`。
本地实测（fix_type=4、28 星、HDOP 0.61）：锚定后 EKF 全局位置与原始 GPS
偏差约 **0.3 m**，此前为纯 DR 位置。

若希望 GPS 同时参与**速度**观测，可把 GPS 放入备用源组的速度源
（如 `EK3_SRC2_VELXY=3`），`EK3_SRC_OPTIONS` bit0 会融合所有源组的速度；
这与位置锚定互不冲突。位置仍只来自本入口的外导航。

| launch 参数 | 默认 | 含义 |
|---|---|---|
| `start_driver` | `true` | false 时只启动转发节点，复用已有速度驱动 |
| `ip` / `port` | `192.168.1.95` / `16171` | DVL TCP 地址 |
| `velocity_topic` / `robot_frame` | `/dvl/velocity` / `base_link` | 输入必须为此机体系的 FLU 速度 |
| `mavlink_topic` / `state_topic` | `/mavlink/to` / `/mavros/state` | 现有 MAVROS 的原始发送入口和连接状态 |
| `connected_topic` / `velocity_valid_topic` / `resetting_topic` | `/dvl/connected` / `/dvl/velocity_valid` / `/dvl/resetting` | 驱动状态输入，可与速度话题一同重映射 |
| `source_system` / `source_component` | `1` / `197` | MAVLink 消息来源，不是目标地址；system 与飞控一致，component 为视觉/惯性里程计组件 |
| `vel_timeout` | `0.5` | 消息源时间戳最大年龄，秒；未来、零时间戳也拒绝 |
| `max_interval` | `1.0` | 最大量测间隔，秒；超时后重新建立基准，也用作此入口驱动的速度超时 |
| `min_input_rate` | `5.0` | 实际速度低于该 Hz 时报告 WARN，不补样 |
| `velocity_std_min` / `velocity_std_max` | `0.1` / `0.9` | m/s，必须与 EK3_VIS_VERR_MIN/MAX 一致 |
| `reset_on_start` / `velocity_rate` | `true` / `0` | 驱动启动时复位 DR，原生有效速度逐条发布 |
| `reconnect_min_delay` / `reconnect_max_delay` | `1` / `30` | 驱动重连退避，秒 |

`/diagnostics` 的 `dvl/fcu_velocity` 显示连接门控、实际输入/输出 Hz、延迟、间隔、
质量、累计发送数和拒绝原因。**发送成功不代表飞控已接受或融合**，需要下面的飞控侧检查。
A50 原生速度可能降到 2 Hz；此时仍按实际频率发送并降级诊断。目标 EKF 的初始化
新鲜度检查约为 200 ms，VISO 健康超时约为 300 ms，不能保证低频下持续健康；
必须在实际离底高度、延迟和声学环境中验证，不可把 2 Hz 重发成 20 Hz 当作有效量测。

### 飞控参数：先在 QGC 手动设置

仅适用于本地 4.2.0-dev。先保存原参数，在 QGC 的 Vehicle Setup → Parameters
搜索以下参数，修改后重启飞控。主机 launch 不自动执行这些修改。

| 参数 | 初始值或设置方式 |
|---|---|
| `EK3_ENABLE` / `EK2_ENABLE` / `AHRS_EKF_TYPE` | `1` / `0` / `3` |
| `VISO_TYPE` | `1`，本版本通用 MAVLink 后端 |
| `VISO_ORIENT` | `0`，主机已经提供车体 FRD 速度 |
| `VISO_POS_X/Y/Z` | 实测 DVL 测量点相对车体参考点的位置，m；向前、向右、向下为正 |
| `VISO_DELAY_MS` | 按实测传输/处理延迟调节，初始可使用固件默认 `10` ms |
| `EK3_VIS_VERR_MIN` / `EK3_VIS_VERR_MAX` | `0.1` / `0.9` m/s，与主机噪声上下限一致 |
| MAVROS 所连接端口的 `SERIALx_PROTOCOL` | 串口链路选择 `2`，MAVLink 2；不要盲目修改不相关端口 |

例如 DVL 在参考点正下方约 10 cm，可先按实测设置 `VISO_POS_Z=0.10`。
此路径的飞控观测模型会利用自身 IMU 和安装位置补偿旋转产生的速度；
不要同时在主机重复补偿杆臂。侧向/前后偏移和飞控 IMU 的实际位置也应核对。

**`VISO_TYPE`、`VISO_ORIENT` 修改后必须重启飞控**：`AP_VisualOdom` 后端只在
启动时按参数创建，不重启时报文能到达但 EKF 完全不会融合（`pos_horiz_abs`
保持 False）。本地实测必须执行。

选择下面一套主源配置：

| 参数 | 无 GPS：DVL 位置＋速度 | 有 GPS：GPS 位置＋DVL 速度 |
|---|---:|---:|
| `EK3_SRC1_POSXY` | `6`（ExternalNav，需要 `send_position=true`） | `3`（GPS） |
| `EK3_SRC1_VELXY` | `6`（ExternalNav） | `6`（ExternalNav） |
| `EK3_SRC1_POSZ` | `1`（Baro/ArduSub 外置水压链路） | `1` |
| `EK3_SRC1_VELZ` | `0` 或 `6` | `0` |
| `EK3_SRC1_YAW` | `1`（Compass） | `1` |
| `EK3_SRC_OPTIONS` | `0` | `0` |

`POSXY=6` + 位置转发是本版本已验证的水下定位组合：EKF 水平位置由 DVL 原生
DR 位姿约束，速度由 `VISION_POSITION_DELTA` 约束，深度由飞控水压计约束。
本地实测 `EKF_STATUS_REPORT.flags=0x33F`（`pos_horiz_abs=True`），
`LOCAL_POSITION_NED` 40 Hz，RViz RobotModel 正常。

**本版本的机体速度路径仍融合 DVL 三轴！** `EK3_SRC1_VELZ=0` 仅避免配置另一条
垂向速度源，不能禁用 `FuseBodyVel()` 内的 DVL z 速度。飞控压力计约束深度位置，
磁罗盘约束航向；必须测试下潜时 DVL 垂向速度和压力深度是否一致。
ROS 压力标定文件只影响 ROS 深度模式，飞控这里仍使用自身的水压计标定。

无 GPS 时，EKF 根据 IMU 预测状态，再通过机体 DVL 速度约束速度误差，
水平位置由校正后的速度持续传播，得到会漂移的相对位置，不要求 DVL 自身的 odom。
这里的 `POSXY=0` 不等于关闭 EKF 位置估计；该版本会进入 body odometry 的 relative aiding。
地图经纬度还需要地理原点：可由 GPS 建立，或向
`/mavros/global_position/set_gp_origin`（`geographic_msgs/GeoPointStamped`）手动提供
作业点的真实纬度、经度、海拔；本节点不生成虚构原点。

GPS 与 DVL 可以同时使用：GPS 修正位置，DVL 修正速度，二者校正同一组 EKF 状态。
若还需要同时使用 GPS 速度与 DVL 速度，可分别在源组中配置 GPS(3) 与 ExternalNav(6)
速度，再开启 `EK3_SRC_OPTIONS` 的 bit 0（保留其他必要位）；这与同时融合两个位置观测不同。
GPS 位置与 DVL 位置在本版本通过 `POSXY` 选择一个，不能仅靠这个参数同时融合两者。
双位置融合需要额外设计。

需要水面/水下切换时，可把 GPS 配置放入 `SRC1`，把上述无 GPS 配置放入 `SRC2`
（分别填写 POSXY/VELXY/POSZ/VELZ/YAW），由 `RCx_OPTION=90` 或
`MAV_CMD_SET_EKF_SOURCE_SET`（42007）选择源组。GPS 丢失不等于已经自动切换；
本节点不自动切组，也不修改原点或重置位置。切换及 GPS 恢复时应观察位置连续性。
[ArduSub 源选择说明](https://ardupilot.org/sub/docs/common-ekf-sources.html)

### 飞控侧验收与回归

1. 确认 QGC 自身显示的压力深度、磁罗盘航向正常，再配置 EKF 并重启。
2. 启动现有 MAVROS，再启动本 launch；检查 `/diagnostics` 的 `dvl/fcu_velocity`。
3. QGC → Analyze Tools → MAVLink Inspector 检查飞控发出的 **`EKF_STATUS_REPORT`（193）**。
   本地 4.2.0-dev 使用该消息，不应以缺少 `ESTIMATOR_STATUS`（230）判断转发失败。
   观察 `EKF_VELOCITY_HORIZ`、`EKF_POS_HORIZ_REL`，有 GPS 时也检查 `EKF_POS_HORIZ_ABS`。
   VISION_POSITION_DELTA 是发给飞控的输入，未被转发回 QGC 时不一定出现在 Inspector 中。
   同时可检查 `SYS_STATUS.onboard_control_sensors_health` 的
   `MAV_SYS_STATUS_SENSOR_VISION_POSITION` 位，它只表示视觉里程计输入健康，不等于已经参与融合。
4. 查看飞控 STATUSTEXT 的 `started relative aiding` 与 `fusing odometry`，结合
   `/mavros/local_position/odom` 和飞控日志中的速度创新检查，不能只依赖一次启动提示。
5. 在水中验证静止、前后/左右运动、转弯、下潜、失锁、恢复、GPS 丢失与恢复。
   尤其确认速度符号、压力深度约束、安装杆臂和真实量测频率。

```bash
# 单元/报文检查
python3 -m pytest -q src/dvl_odometry/tests/test_velocity_bridge.py
# 隔离 ROS/TCP 检查
python3 -m pytest -q src/dvl_odometry/tests/test_ros_integration.py -k velocity_bridge
# 本地 4.2.0-dev SITL + 真 MAVROS；仅在本机隔离端口仿真，不连接真机
ARDUSUB_SITL_BINARY=~/ardupilot/build/sitl/bin/ardusub \
  python3 -m pytest -q src/dvl_odometry/tests/test_ros_integration.py -k sitl_
```

SITL 的 DVL 输入来自 `SIM_STATE` 真值，与模拟运动匹配；不使用 EKF 自身输出冒充真值。
仿真测试中的参数调整、强制解锁与手动控制仅发生在临时目录中的隔离 SITL，
不属于该 launch 的运行行为。仿真验收不能代替真机水中精度和失锁恢复验收。
本地回归覆盖无 GPS 相对辅助、直行/转弯/下潜、DVL 失锁恢复，以及 GPS 位置与 DVL
速度共同工作时的 GPS 丢失、手动位置源切换和恢复。2 Hz 输入仍按约 2 Hz 转发并报告
降级；SITL 实测上述视觉输入健康位会交替健康和超时，不能据此承诺真机低频融合持续有效。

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
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 实际量测频率、发布上限、新鲜度及预测降级状态 |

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
`dvl_raw` 不增加这项估计，角速度保持未知零值和大协方差。

A50 FRD → ROS FLU：位置/速度 `(x,-y,-z)`，姿态 `(roll,-pitch,-yaw)`，协方差 `S C Sᵀ`，`S=diag(1,-1,-1)`。
安装航向偏置由 DVL 的 `mounting_rotation_offset` 对齐车体；主机不再施加该航向旋转，但 FRD→FLU 转换始终执行。
**默认 DVL 输出轴已对齐车体，DVL 测量原点与 base_link 重合**；未补偿非零安装杆臂或任意安装倾角，实际安装须校准或增加外参处理。
两种模式的 `odom` 方向均由 DVL 重置时刻定义。

DVL 消息使用映射到 ROS 时钟的设备测量时间。速度的 `time_of_validity`、
`time_of_transmission`（微秒）和 DR 的 `ts`（秒）必须存在且属于同一设备时钟，
不要求它与主机的绝对时间一致。驱动共享一份最小接收减发送时间偏移，保留设备
处理延迟、量测间隔和已建立基准后的网络积压；重复、倒序及过期报告不重新盖章发布。
重连保留时间基准；ROS 时间倒退会建立新的映射。设备时钟本身倒退时拒收旧时标，
确认设备已稳定后重启驱动以重新建基准。固定的最小网络延迟和首次连接前的积压
无法仅靠单向报文测出；长时间运行仍建议配置设备 NTP。

已核查的 ArduSub 4.2 速度融合路径使用 FC 接收时刻减 `VISO_DELAY_MS`，不使用
`VISION_POSITION_DELTA` 的远端时间戳。修正 ROS 时间戳可拒绝过期数据、匹配姿态及
保留正确的速度采样间隔，但不能替代该固件的延迟补偿；应实测延迟后配置飞控，
不能仅凭话题频率或把 `VISO_DELAY_MS` 一律设为零来判断时序正确。

## 初始化、失锁、重置和 TF

- DVL 两种模式等待有效内置位姿；`dvl_fused` 开启压力深度观测时加载已保存标定并等待首份有效深度，初始化前不发布全零里程计。
- DVL 融合在速度/姿态失效后停止水平外推，持有最后预测水平位置并增长不确定度；仍接受新内置位姿校正。压力数据可继续校正 z；深度、速度均过期时垂向也持位。直接模式无新量测即无新输出。

| 服务 | 类型 | 行为 |
|---|---|---|
| `/dvl_odometry/reset` | `std_srvs/Trigger` | DVL 模式重置设备/预测；压力模式保留水面压力和真实水深 |
| `/dvl_driver/reset_dead_reckoning` | `std_srvs/Trigger` | 底层设备重置；通常使用上层 reset 同步清空预测缓存 |
| `/dvl_odometry/calibrate_gyro` | `std_srvs/Trigger` | 标定 A50 陀螺；设备须静止，最多等待 20 s |

DVL 模式首次连接默认 reset 一次；重连不自动 reset。ACK 后丢弃至少 0.1 s 报告以等待硬件清零，不立即发布虚构零位姿。
显式 reset 会改变局部参考系并使位置跳变；运行中的下游控制/滤波须相应处理。
TF 默认 `publish_tf=false`；打开后仅所选模式广播 `odom→base_link`。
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
`dvl_raw`、`depth_source:=none` 和其他飞控高度输入不要求此文件。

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
| `mode` | `dvl_fused` | 两种模式之一，非法值启动时报错 |
| `ip` / `port` | `192.168.1.95` / `16171` | TCP 地址 |
| `velocity_rate` | `0` | 有效速度发布上限 Hz；0 为原生事件发布 |
| `odom_rate` | `20` | DVL 融合输出 Hz；直接模式忽略 |
| `vel_timeout` / `dr_timeout` | `1.0` / `1.0` | 新鲜度秒数 |
| `angular_filter_tau` | `0.2` | `dvl_fused` 角速度低通时间常数，秒；0 关闭低通 |
| `angular_max_rate` | `3.0` | `dvl_fused` 姿态差分最大可信角速度，rad/s，超过时丢弃估计 |
| `angular_timeout` | `dr_timeout` | `dvl_fused` 相邻 DR 最大间隔和估计有效期，秒；不超过 `dr_timeout` |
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
# 终端一：启动 TCP 模拟器
roslaunch dvl_odometry dvl_simulator.launch
# 终端二：模拟器未提供压力，测试纯 DVL 融合时关闭压力输入：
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
需要测试其他 IMU 使用者时，可保留上面的模拟 DVL 和模拟 IMU；此时应使用隔离的 ROS master，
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

回归会启动独立端口的 ROS master 和模拟器，不连接真实飞控。
存在本地 ArduSub SITL 二进制时还测试速度融合、GPS 位置加 DVL 速度，以及 DVL
位置和速度联合融合转向；真值来自 `SIM_STATE`，不从 EKF 输出反向生成假 DVL。
可用 `ARDUSUB_SITL_BINARY` 指定二进制路径；没有该程序时跳过 SITL 项。
真机验收还需在水中检查：实际速度/DR 频率、三轴速度符号、压力深度基准、安装外参、失锁诊断、恢复底锁及 reset 后参考系变化；模拟测试不能代替水中精度测量。

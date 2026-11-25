#!/usr/bin/env python3
"""End-to-end smoke test on a private ROS master; no vehicle/SITL required."""
import json
import argparse
import math
import os
import signal
import socket
import subprocess
import tempfile
import time
import xmlrpc.client

import numpy as np


def benchmark_native_core():
    """Measure the component budget without renderer/detector CPU contention."""
    import cv2
    from sensors.sonar_preprocessing import preview_geometry, process_raw, ScanConverter
    cv2.setNumThreads(1)
    for rows in (494, 625):
        raw = np.random.default_rng(32).integers(0, 255, (rows, 256), np.uint8)
        geometry, converter = preview_geometry(raw.shape), ScanConverter()
        timings = []
        for index in range(85):
            start = time.perf_counter()
            process_raw(raw, geometry, converter=converter)
            if index >= 5:
                timings.append(1000*(time.perf_counter()-start))
        p95 = float(np.percentile(timings, 95))
        assert p95 < 10., f'{rows}x256 isolated preprocessing P95={p95:.2f} ms exceeds 10 ms'
        print(f'Native preprocessing {rows}x256: isolated P95={p95:.2f} ms', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--range', type=float, default=10., dest='sonar_range')
    args = parser.parse_args()
    benchmark_native_core()
    native_beams = 256 if args.sonar_range == 10. else 512
    native_rows = 494 if args.sonar_range == 10. else int(math.ceil(args.sonar_range / .02)) + 1
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    uri = f'http://127.0.0.1:{port}'
    os.environ['ROS_MASTER_URI'] = uri
    processes = []
    with tempfile.TemporaryDirectory(prefix='bhq750d_ros_') as temporary:
        os.environ['ROS_HOME'] = temporary
        os.environ['ROS_LOG_DIR'] = temporary + '/logs'
        log = open(temporary + '/test.log', 'w+')
        try:
            def start(args):
                p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                processes.append(p)
                return p
            start(['roscore', '-p', str(port)])
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                try:
                    if xmlrpc.client.ServerProxy(uri).getPid('/sonar_test')[0] == 1:
                        break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise AssertionError('private roscore failed to start')
            import rospy
            from geometry_msgs.msg import PoseStamped
            from nav_msgs.msg import Odometry
            from sensor_msgs.msg import Image
            from std_msgs.msg import String, Float64MultiArray, Float32MultiArray
            from visualization_msgs.msg import Marker, MarkerArray
            rospy.init_node('bhq750d_smoke', anonymous=True, disable_signals=True)
            latest, samples, candidates = {}, [], []
            originals, processing_times, pipeline_times = {}, [], []
            subscribers, truth_subscribers = [], []
            def image_received(msg, key):
                latest[key] = msg
                if key == 'image_raw':
                    originals[msg.header.stamp.to_nsec()] = msg
                    if len(originals) > 40:
                        originals.pop(next(iter(originals)))
                elif key == 'debug_image':
                    # Include fan conversion AND detection/annotation in live latency.
                    pipeline_times.append((rospy.Time.now()-msg.header.stamp).to_sec()*1000)
            def processed_metadata_received(msg):
                data = json.loads(msg.data)
                latest['metadata_processed'] = data
                if 'preprocessing_ms' in data:
                    processing_times.append(float(data['preprocessing_ms']))
            for key in ('image', 'image_raw', 'image_processed_raw', 'image_processed',
                        'debug_image', 'instance_raw', 'direct_raw', 'wrt_raw', 'prt_raw'):
                subscribers.append(rospy.Subscriber('/forward_sonar/' + key, Image,
                                   lambda msg, key=key: image_received(msg, key), queue_size=1,
                                   buff_size=8*1024*1024, tcp_nodelay=True))
                if key in ('instance_raw', 'direct_raw', 'wrt_raw', 'prt_raw'):
                    truth_subscribers.append(subscribers[-1])
            subscribers.append(rospy.Subscriber('/forward_sonar/metadata', String,
                               lambda msg: latest.__setitem__('metadata', json.loads(msg.data)), queue_size=1))
            subscribers.append(rospy.Subscriber('/forward_sonar/metadata_processed', String,
                               processed_metadata_received, queue_size=5, tcp_nodelay=True))
            subscribers.append(rospy.Subscriber('/forward_sonar/render_stats', Float64MultiArray,
                               lambda msg: samples.append(msg.data[1]), queue_size=100))
            subscribers.append(rospy.Subscriber('/forward_sonar/scene_candidates', Float32MultiArray,
                               lambda msg: candidates.append(list(msg.data)), queue_size=10))
            odom_pub = rospy.Publisher('/mavros/local_position/odom', Odometry, queue_size=1, latch=True)
            target_pub = rospy.Publisher('/dynamic_target/pose', PoseStamped, queue_size=1, latch=True)
            obstacle_pub = rospy.Publisher('/dynamic_obstacles/markers', MarkerArray, queue_size=1, latch=True)
            launch = start(['roslaunch', 'fls_detector', 'bhq750d_compare.launch', 'show_window:=false',
                            'max_range:=' + str(args.sonar_range)])
            odom, target = Odometry(), PoseStamped()
            odom.header.frame_id = target.header.frame_id = 'map'
            odom.pose.pose.orientation.w = target.pose.orientation.w = 1.
            target.pose.position.x = 8.
            # Broadside aspect for the existing detector's 40-pixel region threshold.
            target.pose.orientation.z = target.pose.orientation.w = math.sqrt(.5)

            def pump(seconds=1.2):
                stop = time.monotonic() + seconds
                while time.monotonic() < stop:
                    assert launch.poll() is None, 'ROS launch exited early'
                    odom.header.stamp = target.header.stamp = rospy.Time.now()
                    odom_pub.publish(odom)
                    target_pub.publish(target)
                    time.sleep(.05)
            def labels():
                return np.frombuffer(latest['instance_raw'].data, dtype='<u2')
            def target_detected():
                return any(abs(data[1 + 8*i] - 8.) < .8 and abs(data[2 + 8*i]) < math.radians(10)
                           for data in candidates if data
                           for i in range(min(int(data[0]), (len(data)-1)//8)))
            pump(3.)
            for _ in range(10):
                if target_detected():
                    break
                pump(.5)
            assert {'image', 'image_raw', 'instance_raw', 'metadata', 'image_processed_raw',
                    'image_processed', 'metadata_processed'} <= latest.keys(), 'missing topics'
            assert latest['image'].width == 512 and latest['image'].height == 256
            assert latest['image_raw'].width == native_beams and latest['image_raw'].height == native_rows
            assert latest['image'].encoding == latest['image_raw'].encoding == 'mono8'
            assert latest['image_processed'].width == 512 and latest['image_processed'].height == 256
            assert latest['image_processed_raw'].width == native_beams and latest['image_processed_raw'].height == native_rows
            assert rospy.get_param('/forward_sonar_target_detector/image_topic') == '/forward_sonar/image_processed'
            assert rospy.get_param('/forward_sonar_target_detector/input_preprocessed') is True
            assert rospy.get_param('/forward_sonar_target_detector/denoise_method') == 'none'
            assert rospy.get_param('/forward_sonar_target_detector/range_norm_enabled') is False
            processed_msg = latest['image_processed_raw']
            source_msg = originals[processed_msg.header.stamp.to_nsec()]
            assert processed_msg.header == source_msg.header, 'processed image lost source header'
            from sensors.sonar_preprocessing import normalize_geometry, preprocess_raw
            source_array = np.frombuffer(source_msg.data, np.uint8).reshape(source_msg.height, source_msg.step)[:, :source_msg.width]
            output_array = np.frombuffer(processed_msg.data, np.uint8).reshape(processed_msg.height, processed_msg.width)
            geometry = normalize_geometry(latest['metadata'], source_array.shape)
            assert np.array_equal(output_array, preprocess_raw(source_array, geometry)), 'online preprocessing differs from the shared core'
            assert latest['metadata']['vertical_fov_deg'] == 20.
            assert len(latest['metadata']['beam_angles_deg']) == native_beams
            assert rospy.get_param('/forward_sonar_sim/noise_beam_bias_db') == []
            assert latest['metadata']['noise_profile_range_m'] == 10.
            native = latest['image_raw']
            raw = np.frombuffer(native.data, np.uint8).reshape(native.height, native.step)[:, :native.width]
            mid = native_beams // 2
            center = raw[40:450, mid-2:mid+3].mean()
            flanks = np.concatenate([raw[40:450, mid-10:mid-5], raw[40:450, mid+6:mid+11]], axis=1).mean()
            assert abs(center-flanks) < 5., 'center stripe persists in measured background'
            assert 1 in labels(), 'target absent from direct instance mask'
            assert target_detected(), 'detector did not recover the isolated 8 m target'
            assert max(np.frombuffer(latest['image'].data, np.uint8)) > 80, 'display transfer hides target'
            # Block the entire target using a single foreground object.
            marker = Marker()
            marker.header.frame_id = 'map'
            marker.ns, marker.id, marker.type = 'test', 10, Marker.CUBE
            marker.pose.orientation.w = 1.
            marker.pose.position.x = 4.
            marker.scale.x = marker.scale.y = marker.scale.z = 2.
            obstacle_pub.publish(MarkerArray(markers=[marker])); pump()
            assert 1 not in labels(), 'occluded target leaked through obstacle'
            marker.action = Marker.DELETE
            obstacle_pub.publish(MarkerArray(markers=[marker])); pump()
            assert 1 in labels(), 'marker DELETE did not restore target'
            marker.action = Marker.ADD
            marker.lifetime = rospy.Duration(1.)
            marker.header.stamp = rospy.Time.from_sec(1.)
            obstacle_pub.publish(MarkerArray(markers=[marker])); pump(.4)
            assert 1 not in labels(), 'marker lifetime must start at receipt, not the historical header stamp'
            pump(1.)
            assert 1 in labels(), 'expired marker still occludes target'
            target.pose.position.z = 3.
            pump(); assert 1 not in labels(), 'target outside vertical aperture still visible'
            pitch = -math.atan2(3., 8.)
            odom.pose.pose.orientation.y, odom.pose.pose.orientation.w = math.sin(pitch/2), math.cos(pitch/2)
            pump(); assert 1 in labels(), 'platform pitch did not restore elevated target'
            # Native radii are slant distances, not the former horizontal x coordinate.
            m = latest['instance_raw']; coordinates = np.where(labels().reshape(m.height, m.width) == 1)[0]
            measured = np.median(coordinates) * latest['metadata']['range_resolution_m']
            assert abs(measured - math.hypot(8., 3.)) < .8, (measured, 'slant projection mismatch')
            odom.pose.pose.orientation.y, odom.pose.pose.orientation.w = 0., 1.
            target.pose.position.z = 0.
            markers = []
            for i in range(16):
                m = Marker();m.header.frame_id = 'map';m.ns = 'performance';m.id = i
                m.type = (Marker.SPHERE, Marker.CUBE, Marker.CYLINDER)[i % 3]
                angle = math.radians(-55 + 110*i/15)
                m.pose.position.x, m.pose.position.y = 6*math.cos(angle), 6*math.sin(angle)
                m.pose.orientation.w = 1.
                m.scale.x = m.scale.y = m.scale.z = .7
                markers.append(m)
            # Benchmark the deployed perception graph after truth checks above,
            # without streaming several megabytes of test-only powers/labels.
            for subscription in truth_subscribers:
                subscription.unregister()
            obstacle_pub.publish(MarkerArray(markers=markers))
            samples.clear();processing_times.clear();pipeline_times.clear();pump(4.)
            assert len(samples) >= 25, 'renderer did not sustain a live stream'
            p95 = float(np.percentile(samples[3:], 95))
            assert p95 < 100., f'ROS frame P95={p95:.1f} ms exceeds 100 ms'
            assert len(processing_times) >= 25 and len(pipeline_times) >= 25, 'processed stream did not sustain 10 Hz'
            processing_p95 = float(np.percentile(processing_times[3:], 95))
            pipeline_p95 = float(np.percentile(pipeline_times[3:], 95))
            print(f'ROS performance: renderer P95={p95:.2f} ms, preprocessing P95={processing_p95:.2f} ms, end-to-end P95={pipeline_p95:.2f} ms', flush=True)
            # The 10 ms component budget is measured above in isolation. Live
            # stage wall time also includes preemption by concurrent rendering;
            # the acceptance budget here is the entire image-to-detection path.
            assert pipeline_p95 < 100., f'pipeline P95={pipeline_p95:.1f} ms exceeds 100 ms'
            print(f'PASS ROS: original/processed topics, paired metadata, detector, occlusion/DELETE/lifetime, pitch/slant, 16 obstacles; renderer P95={p95:.2f} ms, preprocessing P95={processing_p95:.2f} ms, end-to-end P95={pipeline_p95:.2f} ms')
        except Exception:
            if 'latest' in locals() and 'image' in latest:
                import cv2
                msg = latest['image']
                array = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
                cv2.imwrite('/tmp/bhq750d_ros_failure.png', array)
                captured = {'metadata': np.array(json.dumps(latest['metadata']))}
                for key in ('image_raw', 'image_processed_raw', 'image_processed', 'instance_raw'):
                    if key in latest:
                        frame = latest[key]
                        dtype = '<u2' if frame.encoding == '16UC1' else np.uint8
                        captured[key] = np.frombuffer(frame.data, dtype).reshape(frame.height, frame.width)
                np.savez_compressed('/tmp/bhq750d_ros_failure_%gm.npz' % args.sonar_range, **captured)
                print('debug:', {k: len(v.data) for k, v in latest.items() if hasattr(v, 'data')},
                      'recent candidate counts:', [int(c[0]) if c else 0 for c in candidates[-3:]],
                      'max intensity:', array.max())
            log.flush();log.seek(0)
            print(log.read()[-12000:])
            raise
        finally:
            for process in reversed(processes):
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                    try:
                        process.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            log.close()


if __name__ == '__main__':
    main()

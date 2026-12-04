"""Subscribe inside the Pi's ROS workspace and emit plain pose rows."""
import logging
import math
import struct
import time

POINT_FIELD_FLOAT32 = 7  # sensor_msgs/PointField.FLOAT32


def cloud_points(msg):
    fields = {field.name: field for field in msg.fields}
    if any(axis not in fields or fields[axis].datatype != POINT_FIELD_FLOAT32 or fields[axis].count != 1
           for axis in "xyz"):
        raise ValueError("Expected FLOAT32 XYZ fields on /pointCloud.")
    offsets = [fields[axis].offset for axis in "xyz"]
    unpack = struct.Struct(">f" if msg.is_bigendian else "<f").unpack_from
    for row in range(msg.height):
        for column in range(msg.width):
            start = row * msg.row_step + column * msg.point_step
            values = [unpack(msg.data, start + offset)[0] for offset in offsets]
            yield [value if math.isfinite(value) else None for value in values]


def receive_poses(emit, stop, ready, *, emit_cloud=None, cloud_topic="/pointCloud",
                  node_name="spirob_experiment_recorder"):
    import rclpy
    from motion_capture_tracking_interfaces.msg import NamedPoseArray
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions

    context = rclpy.Context()
    rclpy.init(context=context, signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node(node_name, context=context)
    executor = SingleThreadedExecutor(context=context)
    executor.add_node(node)

    def receive(msg):
        now = time.monotonic()
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        for body in msg.poses:
            p, q = body.pose.position, body.pose.orientation
            values = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
            if all(map(math.isfinite, values)) and sum(value**2 for value in values[3:]) > 0:
                emit(now, stamp, msg.header.frame_id, body.name, values)
                if not ready.is_set():
                    ready.set()
                    logging.getLogger(__name__).info("Mocap ready: received first valid /poses sample (%s).", body.name)

    node.create_subscription(NamedPoseArray, "/poses", receive, qos_profile_sensor_data)
    try:
        if emit_cloud is not None:
            from sensor_msgs.msg import PointCloud2

            node.create_subscription(PointCloud2, cloud_topic, emit_cloud, qos_profile_sensor_data)
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        executor.shutdown()
        node.destroy_node()
        context.try_shutdown()

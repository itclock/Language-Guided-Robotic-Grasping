"""Manual no-motion ROS integration probe for CLI timeout and SIGINT cleanup.

Run after sourcing the workspace. Creates private Action names only; it never
contacts Unity, a model, MoveIt or the ordinary grasp Actions.
"""
import json
import os
import signal
import threading
import time
import uuid

import rclpy
from action_msgs.msg import GoalStatus
from rclpy.action import ActionClient, ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from robot_control_interfaces.action import PreflightPreparedGrasp
from robot_grasp_orchestrator.grasp_cli import wait_future, wait_preflight_result


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    server_node, client_node = Node('preflight_probe_server'), Node('preflight_probe_client')
    name = '/preflight_cancel_probe_' + uuid.uuid4().hex

    def execute(handle):
        result = PreflightPreparedGrasp.Result()
        deadline = time.monotonic() + 2.
        while time.monotonic() < deadline:
            if handle.is_cancel_requested:
                result.success = False
                result.message = 'private no-motion operation canceled'
                handle.canceled()
                return result
            time.sleep(.005)
        handle.abort()
        return result

    server = ActionServer(server_node, PreflightPreparedGrasp, name,
                          execute_callback=execute, cancel_callback=lambda _: CancelResponse.ACCEPT,
                          callback_group=ReentrantCallbackGroup())
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(server_node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    client = ActionClient(client_node, PreflightPreparedGrasp, name)
    rows = []
    try:
        if not client.wait_for_server(timeout_sec=5.):
            raise RuntimeError('Private Action discovery timed out')
        for mode in ('timeout', 'sigint'):
            goal = PreflightPreparedGrasp.Goal()
            goal.plan_id = 'no-motion-probe'
            handle = wait_future(client_node, client.send_goal_async(goal), 3.)
            timer = None
            if mode == 'sigint':
                timer = threading.Timer(.05, lambda: os.kill(os.getpid(), signal.SIGINT))
                timer.start()
            try:
                wait_preflight_result(client_node, handle, .05 if mode == 'timeout' else 2.)
                raise AssertionError('Expected interrupted wait')
            except (TimeoutError, KeyboardInterrupt):
                result = wait_future(client_node, handle.get_result_async(), 2.)
                if result.status != GoalStatus.STATUS_CANCELED or not rclpy.ok():
                    raise AssertionError('Cancellation did not finish with a usable client context')
                rows.append(dict(mode=mode, status=result.status, context_alive=True))
            finally:
                if timer:
                    timer.cancel()
                    timer.join()
        print(json.dumps(dict(passed=True, cases=rows, formal_unity_connected=False, motion_sent=False)))
    finally:
        client.destroy()
        executor.shutdown(timeout_sec=3.)
        thread.join(timeout=3.)
        server.destroy()
        client_node.destroy_node()
        server_node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

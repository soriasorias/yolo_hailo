from launch import LaunchDescription
from launch.actions import ExecuteProcess
import os


def generate_launch_description():

    # Ruta a tu venv
    venv_python = '/home/cic/hailo-apps-infra/venv_hailo_apps/bin/python'

    # Ruta al script
    script_path = '/home/cic/hailo_projects/hailo_ros_ws/src/hailo_ros/hailo_ros/detection_rpi.py'

    return LaunchDescription([

        ExecuteProcess(
            cmd=[
                venv_python,
                script_path
            ],
            output="screen"
        )

    ])

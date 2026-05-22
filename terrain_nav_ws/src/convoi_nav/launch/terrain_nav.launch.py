from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([

        # TerraPn: terrain segmentation-based DWA navigation
        Node(
            package='terrapn_nav',
            executable='outdoor_dwa',
            name='terrapn_outdoor_dwa',
            output='screen',
        ),

        # VERN: vegetation-aware navigation
        Node(
            package='vern_nav',
            executable='dwa_costmap',
            name='vern_dwa_costmap',
            output='screen',
        ),

        # VERN: vegetation classification inference
        Node(
            package='vern_nav',
            executable='inference_v2',
            name='vern_inference',
            output='screen',
        ),

        # MIM: multi-layer intensity map navigation
        Node(
            package='mim_nav',
            executable='dwa_mlim',
            name='mim_dwa',
            output='screen',
        ),

        # ConVOI: VLM-based path planning (GPT)
        Node(
            package='convoi_nav',
            executable='gpt_v5',
            name='convoi_gpt',
            output='screen',
        ),

        # ConVOI: trajectory planner
        Node(
            package='convoi_nav',
            executable='planner_spot',
            name='convoi_planner',
            output='screen',
        ),
    ])
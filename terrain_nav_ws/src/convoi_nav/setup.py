from setuptools import find_packages, setup

package_name = 'convoi_nav'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/terrain_nav.launch.py']), 
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='pranavsai',
    maintainer_email='pakurati@umd.edu',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'gpt_v5 = convoi_nav.gpt_v5:main',
            'planner_spot = convoi_nav.planner_spot:main',
        ],
    },
)

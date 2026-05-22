from setuptools import find_packages, setup

package_name = 'vern_nav'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/costmap_params.yaml']),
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
            'dwa_costmap = vern_nav.dwa_costmap:main',
            'inference_v2 = vern_nav.inference_v2:main'
        ],
    },
)

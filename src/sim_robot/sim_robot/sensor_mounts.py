"""Read the aligned sensor mounts shared by Gazebo, TF, and RGB-D ranging."""

from pathlib import Path
from xml.etree import ElementTree

from ament_index_python.packages import get_package_share_directory


MODEL_NAMES = {'rover': 'sim_robot', 'drone': 'office_tracker_drone'}


def _model(vehicle):
    model_path = (Path(get_package_share_directory('sim_robot')) / 'models'
                  / MODEL_NAMES[vehicle] / 'model.sdf')
    return ElementTree.parse(model_path).getroot().find('model')


def mounts(vehicle):
    model = _model(vehicle)
    return {
        link: tuple(float(value) for value in model.findtext(f"link[@name='{link}']/pose").split()[:3])
        for link in ('lidar_link', 'camera_link')
    }


def downward_camera_offset():
    pose = _model('drone').findtext("link[@name='base_link']/sensor[@name='down_rgbd']/pose")
    return tuple(float(value) for value in pose.split()[:3])

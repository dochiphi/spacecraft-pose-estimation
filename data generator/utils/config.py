
class Config:
    Verbose = False
    image_resolution_x = 1280
    image_resolution_y = 720
    total_images_to_generate = 3000
    image_start_index = 0
    save_annotations_file_after_every_n_images = 25
    export_transformation_matrices = True
    camera_to_object_distance_range = (0.05, 0.6)   # close-range grasp regime # (min_distance, max_distance) in metres, set to None to disable
    alias_prone_fraction = 0.0   # fraction of frames oriented near-head-on to a face
    default_position_bounds = {
        'x': (-2.0, 2.0),
        'y': (-1.215, 1.215),
        'z': (0.93, 2.0)
    }
    export_path = "/home/ethan_vision/Vision_with_depth/Robot-Vision/data generator/utils/test_export_05_60_3000_no_alias"

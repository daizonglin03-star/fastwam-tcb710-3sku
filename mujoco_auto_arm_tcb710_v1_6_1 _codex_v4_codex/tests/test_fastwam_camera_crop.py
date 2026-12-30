import unittest

import cv2
import numpy as np

from scripts.fastwam_online_sim_endpoint import resize_policy_rgb


class PolicyCameraCropTest(unittest.TestCase):
    def test_native_crop_uses_same_interpolation_as_training_and_preserves_rgb(self):
        rng=np.random.default_rng(91)
        rgb=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        before=rgb.copy()
        actual=resize_policy_rgb(rgb,[120,120,360,360])
        np.testing.assert_array_equal(actual,cv2.resize(rgb[120:360,120:360],(224,224),
                                                      interpolation=cv2.INTER_AREA))
        np.testing.assert_array_equal(resize_policy_rgb(rgb),cv2.resize(rgb,(224,224),
                                                                     interpolation=cv2.INTER_AREA))
        np.testing.assert_array_equal(rgb,before)

    def test_invalid_crop_is_rejected_before_camera_input_is_returned(self):
        rgb=np.zeros((480,640,3),dtype=np.uint8)
        for crop in ([0,0,641,480],[-1,0,1,1],[120,120,120,360]):
            with self.subTest(crop=crop),self.assertRaises(ValueError):
                resize_policy_rgb(rgb,crop)
        with self.assertRaisesRegex(ValueError,'resolution'):
            resize_policy_rgb(np.zeros((240,320,3),dtype=np.uint8),[0,0,100,100])


if __name__=='__main__':
    unittest.main()

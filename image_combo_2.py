import numpy as np
from scipy.spatial import KDTree
import random
import math
from PIL import Image, ImageOps, ImageDraw, ImageEnhance, ImageFilter
from typing import List, Tuple, Union, Dict
import numpy as np
import random
from PIL import Image, ImageOps
from typing import List, Tuple, Union, Dict
from image import IMAGE_OBJECT
from PIL import ImageEnhance
import colorsys
import cv2
import math
from skimage.filters import threshold_otsu
import os
import numpy as np
from PIL import Image
import os
import random
import matplotlib.pyplot as plt
from matplotlib import cm
class SET_COMB:
        def __init__(
              self,
              positive_images: List[IMAGE_OBJECT],
              negative_images: List[IMAGE_OBJECT],
              
              background: IMAGE_OBJECT,
              pos_neg_ratio: float,
              num_obj: int,
              max_overlap_percent: float = 5,
              size_distribution: Tuple[float, float] = (0.8, 1.2),
              random_sort: bool = True,
              max_visibility_reduction_percent: float = 10,
              min_visibility_percent: float = 50,
              edge_blur_radius: float = 3.0,
              # New 3D parameters
              enable_3d_perspective: bool = False,
              enable_grid_placement: bool = False,  # New flag for grid placement
              vanishing_point: Tuple[float, float] = None,  # (x, y) as ratio of image size (0.5, 0.3) = center-top
              depth_layers: int = 5,  # Number of depth layers
              perspective_strength: float = 0.7,  # How strong the perspective effect is (0-1)
              depth_blur_strength: float = 2.0,  # Blur strength for distant objects
              size_depth_ratio: float = 0.3  # How much size changes with depth (0.1 = subtle, 0.8 = dramatic)
          ):
            self.positive_images = positive_images
            self.negative_images = negative_images
            self.background = background.copy()  # Keep original clean
            self.pos_neg_ratio = pos_neg_ratio
            self.num_obj = num_obj
            self.max_overlap_percent = max_overlap_percent
            self.size_distribution = size_distribution
            self.random_sort = random_sort
            self.max_visibility_reduction_percent = max_visibility_reduction_percent
            self.edge_blur_radius = edge_blur_radius

            # 3D Perspective settings
            self.enable_3d_perspective = enable_3d_perspective
            self.enable_grid_placement = enable_grid_placement
            self.depth_layers = depth_layers
            self.perspective_strength = perspective_strength
            self.depth_blur_strength = depth_blur_strength
            self.size_depth_ratio = size_depth_ratio
            
            # Canvas dimensions and maps
            self.bg_w, self.bg_h = background.size
            
            # Set vanishing point (default to center-top for natural perspective)
            if vanishing_point is None:
                self.vanishing_point = (self.bg_w * 0.5, self.bg_h * 0.3)
            else:
                self.vanishing_point = (vanishing_point[0] * self.bg_w, vanishing_point[1] * self.bg_h)
            
            self.occupancy_map = np.zeros((self.bg_h, self.bg_w), dtype=bool)
            self.visibility_map = np.zeros((self.bg_h, self.bg_w), dtype=np.int16)
            self.segmentation_map = np.zeros((self.bg_h, self.bg_w), dtype=np.int16)  # For object IDs
            self.depth_map = np.zeros((self.bg_h, self.bg_w), dtype=np.float32)  # For 3D depth tracking

            self.num_pos = int(self.num_obj * self.pos_neg_ratio)
            self.num_neg = self.num_obj - self.num_pos

            # Store placed objects
            self.placed_objects = []
            self.next_obj_id = 1  # Start IDs at 1 (0 is background)
            self.next_obj_id_neg = -1
            self.original_areas = {}  # Dict to store original visible areas {obj_id: area}
            self.current_visible_areas = {}  # Dict to track current visible areas {obj_id: area}
            self.min_visibility_percent = min_visibility_percent
            self.neg_idx = 0
            self.pos_idx = 0



        def _get_perspective_scale(self, depth: float) -> float:
            """Calculate object scale based on depth with layer-dependent perspective intensity
            - Few layers (e.g., 4) = less size variation (objects more similar in size)
            - Many layers (e.g., 100) = strong size variation (strong perspective effect)
            - depth 0.0 (far) = smaller objects
            - depth 0.5 (middle) = original object size (reference)
            - depth 1.0 (near) = larger objects
            """
            if not self.enable_3d_perspective:
                return 1.0
            
            if self.depth_layers <= 5:
                min_scale = 0.8  
                max_scale = 1.2  
            elif self.depth_layers <= 20:
                min_scale = 0.6  
                max_scale = 1.5  
            elif self.depth_layers <= 50:
                min_scale = 0.4  
                max_scale = 1.8  
            else:
                min_scale = 0.2  
                max_scale = 2.5  
            reference_depth = 0.5
            
            if depth <= reference_depth:
                scale_factor = depth / reference_depth 
                scale = min_scale + (1.0 - min_scale) * scale_factor
            else:
                scale_factor = (depth - reference_depth) / (1.0 - reference_depth)  
                scale = 1.0 + (max_scale - 1.0) * scale_factor
            final_scale = 1.0 + (scale - 1.0) * self.size_depth_ratio
            return max(0.1, final_scale) 
        
        def _get_depth_blur_radius(self, depth: float) -> float:
            """Calculate blur radius based on depth (depth of field effect)"""
            if not self.enable_3d_perspective:
                return max(1.0, self.edge_blur_radius)
            focus_depth = 0.4  
            blur_distance = abs(depth - focus_depth)
            blur_radius = self.edge_blur_radius + (blur_distance * self.depth_blur_strength)
            return max(1.0, min(blur_radius, 15.0))


      

        def _generate_valid_position_2d(self, mask: np.ndarray, max_attempts: int = 100) -> Union[Tuple[int, int], None]:
            """Original 2D positioning logic (fallback)"""
            img_w, img_h = mask.shape[1], mask.shape[0]
            min_x, max_x = 0, max(1, self.bg_w - img_w)
            min_y, max_y = 0, max(1, self.bg_h - img_h)

            if len(self.placed_objects) == 0:
                return (random.randint(min_x, max_x), random.randint(min_y, max_y))

            # Try systematic grid first
            grid_size = min(15, max(3, int(min(self.bg_w, self.bg_h) / max(img_w, img_h))))
            x_grid = np.linspace(min_x, max_x, grid_size).astype(int)
            y_grid = np.linspace(min_y, max_y, grid_size).astype(int)

            np.random.shuffle(x_grid)
            np.random.shuffle(y_grid)

            for x in x_grid:
                for y in y_grid:
                    overlap = self._calculate_pixel_overlap(mask, (x, y))
                    if overlap > self.max_overlap_percent:
                        continue
                    
                    if self._check_visibility_constraints(mask, (x, y)):
                        return (x, y)

            # Fallback to random sampling
            for _ in range(max_attempts):
                x = random.randint(min_x, max_x)
                y = random.randint(min_y, max_y)
                
                overlap = self._calculate_pixel_overlap(mask, (x, y))
                if overlap > self.max_overlap_percent:
                    continue
                    
                if self._check_visibility_constraints(mask, (x, y)):
                    return (x, y)

            return None

        def _get_random_object(self) -> Tuple[Image.Image, str]:
            """Randomly select a positive or negative object based on remaining counts"""
          
            if self.negative_images is None: 
                image = self.positive_images[self.pos_idx]
                self.pos_idx = (self.pos_idx + 1) % len(self.positive_images)  
                return image, 'positive'
            
            remaining_pos = self.num_pos - sum(1 for obj in self.placed_objects if obj['type'] == 'positive')
            remaining_neg = self.num_neg - sum(1 for obj in self.placed_objects if obj['type'] == 'negative')
          
            if remaining_pos <= 0:
                image = self.negative_images[self.neg_idx]
                self.neg_idx = (self.neg_idx + 1) % len(self.negative_images)  
                return image, 'negative'
            
            if remaining_neg <= 0:
                image = self.positive_images[self.pos_idx]
                self.pos_idx = (self.pos_idx + 1) % len(self.positive_images) 
                return image, 'positive'

            if random.random() < remaining_pos / (remaining_pos + remaining_neg):
                image = self.positive_images[self.pos_idx]
                self.pos_idx = (self.pos_idx + 1) % len(self.positive_images) 
                return image, 'positive'
            else:
                image = self.negative_images[self.neg_idx]
                self.neg_idx = (self.neg_idx + 1) % len(self.negative_images)  
                return image, 'negative'
            
        def _get_transformed_object(self, img: Image.Image, depth: float = 0.5, position: Tuple[int, int] = None) -> Tuple[Image.Image, np.ndarray, float]:
          """Apply random rotation and scaling to an object, with vivid 3D perspective support"""

          angle = random.randint(0, 359)
          center, sigma = self.size_distribution
          base_target_len = int(np.clip(np.random.normal(center, sigma), 40, 500))
          if self.enable_3d_perspective:
            perspective_scale = self._get_perspective_scale(depth)
            target_max_len = int(base_target_len * perspective_scale)
            
            target_max_len = max(40, min(target_max_len, 800))  
          else:
            target_max_len = base_target_len

          original_width, original_height = img.size
          
          diagonal = math.sqrt(original_width**2 + original_height**2)
          scale = target_max_len / diagonal
    
          new_width = int(original_width * scale)
          new_height = int(original_height * scale)
          
        
          min_size = 40  
          target_width = target_max_len
          target_height = target_max_len
          
        
          img_ratio = original_width / original_height
          target_ratio = target_width / target_height 
          if img_ratio > target_ratio:
              
              new_width = target_width
              new_height = int(target_width / img_ratio)
          else:
             
              new_height = target_height
              new_width = int(target_height * img_ratio)
          if min(new_width, new_height) < min_size:
              scale_factor = min_size / min(new_width, new_height)
              new_width = int(new_width * scale_factor)
              new_height = int(new_height * scale_factor)

          new_size = (new_width, new_height)
          img = img.resize(new_size, Image.BILINEAR)
          img = img.rotate(angle, expand=True, resample=Image.BILINEAR)
          if img.mode != 'RGBA':
              img = img.convert('RGBA')
          alpha = img.getchannel('A')  
          alpha_np = np.array(alpha)
          threshold = 50   
          
          binary_mask = alpha_np > threshold
          return img, binary_mask, angle


        def _update_occupancy(self, mask: np.ndarray, position: Tuple[int, int], obj_id: int):
          """Updated version that tracks visibility per object and preserves transparency holes"""
          x, y = position
          img_w, img_h = mask.shape[1], mask.shape[0]

          x1 = max(0, x)
          y1 = max(0, y)
          x2 = min(self.bg_w, x + img_w)
          y2 = min(self.bg_h, y + img_h)

          if x1 >= x2 or y1 >= y2:
              return

          mask_region = mask[(y1-y):(y2-y), (x1-x):(x2-x)]
          self._update_visible_areas_before_placement(mask_region, (x1, y1, x2, y2), obj_id)
          self.occupancy_map[y1:y2, x1:x2] |= mask_region
          self.visibility_map[y1:y2, x1:x2][mask_region] += 1
          if obj_id > 0:
              self.segmentation_map[y1:y2, x1:x2][mask_region] = obj_id
          else:
              self.segmentation_map[y1:y2, x1:x2][mask_region] = 0

        def _update_visible_areas_before_placement(self, new_mask_region: np.ndarray, region: Tuple[int, int, int, int], new_obj_id: int):
            """Update visibility counts for existing objects BEFORE placing new object
            
            CRITICAL: Only count pixels as "newly obscured" if the new object is OPAQUE there.
            Holes in the new object should NOT reduce visibility of objects underneath.
            """
            x1, y1, x2, y2 = region
            affected_ids = np.unique(self.segmentation_map[y1:y2, x1:x2])
            affected_ids = [id for id in affected_ids if id > 0 and id != new_obj_id]
            
            for obj_id in affected_ids:
                obj_mask = (self.segmentation_map[y1:y2, x1:x2] == obj_id)
                newly_obscured = np.sum(obj_mask & new_mask_region)
                if obj_id in self.current_visible_areas and newly_obscured > 0:
                    old_visible = self.current_visible_areas[obj_id]
                    new_visible = max(0, old_visible - newly_obscured)
                    self.current_visible_areas[obj_id] = new_visible
                    if False and obj_id in self.original_areas and self.original_areas[obj_id] > 0:
                        old_pct = (old_visible / self.original_areas[obj_id]) * 100
                        new_pct = (new_visible / self.original_areas[obj_id]) * 100
                        print(f"    Object {obj_id} visibility: {old_pct:.1f}% → {new_pct:.1f}% (lost {newly_obscured} pixels)")
                    


        def _check_visibility_constraints(self, new_mask: np.ndarray, position: Tuple[int, int]) -> bool:
            """Check if placing this object would reduce any existing object's visibility below threshold"""
            x, y = position
            img_w, img_h = new_mask.shape[1], new_mask.shape[0]

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(self.bg_w, x + img_w)
            y2 = min(self.bg_h, y + img_h)

            if x1 >= x2 or y1 >= y2:
                return True  
            new_mask_region = new_mask[(y1-y):(y2-y), (x1-x):(x2-x)]
            affected_ids = np.unique(self.segmentation_map[y1:y2, x1:x2])
            affected_ids = [id for id in affected_ids if id > 0]  
            min_projected_visibility_pct = 100.0  
            total_pixels_lost = 0
            
            for obj_id in affected_ids:
                obj_mask = (self.segmentation_map[y1:y2, x1:x2] == obj_id)
                newly_obscured = np.sum(obj_mask & new_mask_region)
                total_pixels_lost += newly_obscured
                
                if newly_obscured > 0:  
                    if obj_id in self.current_visible_areas and obj_id in self.original_areas:
                        current_visible = self.current_visible_areas[obj_id]
                        projected_visible = max(0, current_visible - newly_obscured)
                        original_area = self.original_areas[obj_id]
                        
                        if original_area > 0:
                            projected_visibility_pct = (projected_visible / original_area) * 100
                            min_projected_visibility_pct = min(min_projected_visibility_pct, projected_visibility_pct)
                            if projected_visibility_pct < self.min_visibility_percent:
                                return False  
           
            return True  

        def _calculate_pixel_overlap(self, new_mask: np.ndarray, position: Tuple[int, int]) -> Tuple[float, int]:
            """Calculate exact pixel overlap percentage with existing objects,
            and count of new_mask pixels that fall outside the background image.
            """
            x, y = position
            img_w, img_h = new_mask.shape[1], new_mask.shape[0]

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(self.bg_w, x + img_w)
            y2 = min(self.bg_h, y + img_h)

            if x1 >= x2 or y1 >= y2:
                total_pixels = np.sum(new_mask)
                return 0.0, total_pixels  
            new_mask_region = new_mask[(y1 - y):(y2 - y), (x1 - x):(x2 - x)]
            occupancy_region = self.occupancy_map[y1:y2, x1:x2]

            overlap_pixels = np.sum(new_mask_region & occupancy_region)
            visible_pixels = np.sum(new_mask_region)
            total_pixels = np.sum(new_mask)
            outside_pixels = total_pixels - visible_pixels
            overlap_pixels += outside_pixels
            overlap_percent = (overlap_pixels / visible_pixels * 100) if visible_pixels > 0 else 0.0
            return overlap_percent

        def get_grid_positions(self,image_width=1024, image_height=1024, cell_size=100, mode="top", VP_mode="end", vp_distance_factor=0.3):
            cell_positions = []
            if mode == "top":
                if VP_mode == "close":
                    VP = (image_width / 2, image_height * 0.2)
                else:
                    VP = (image_width / 2, -image_height * vp_distance_factor)
                start_y = image_height
                horizontal = True
            elif mode == "bottom":
                if VP_mode == "close":
                    VP = (image_width / 2, image_height * 0.8)
                else:
                    VP = (image_width / 2, image_height * (1 + vp_distance_factor))
                start_y = 0
                horizontal = True
            elif mode == "left":
                if VP_mode == "close":
                    VP = (image_width * 0.2, image_height / 2)
                else:
                    VP = (-image_width * vp_distance_factor, image_height / 2)
                start_x = image_width
                horizontal = False
            elif mode == "right":
                if VP_mode == "close":
                    VP = (image_width * 0.8, image_height / 2)
                else:
                    VP = (image_width * (1 + vp_distance_factor), image_height / 2)
                start_x = 0
                horizontal = False
            else:
                raise ValueError("Mode must be 'top', 'bottom', 'left', or 'right'")

            if horizontal:
                y = start_y
                depth_lines = []
                
                if mode == "top":
                    while y > VP[1] + 1:
                        depth_lines.append(y)
                        dist_from_vp = abs(y - VP[1])
                        scale_factor = dist_from_vp / abs(start_y - VP[1])
                        next_spacing = cell_size * scale_factor
                        y -= next_spacing
                else: 
                    while y < VP[1] - 1:
                        depth_lines.append(y)
                        dist_from_vp = abs(y - VP[1])
                        scale_factor = dist_from_vp / abs(start_y - VP[1])
                        next_spacing = cell_size * scale_factor
                        y += next_spacing

            else:  
                x = start_x
                depth_lines = [] 
                if mode == "left":
                    while x > VP[0] + 1:
                        depth_lines.append(x)
                        dist_from_vp = abs(x - VP[0])
                        scale_factor = dist_from_vp / abs(start_x - VP[0])
                        next_spacing = cell_size * scale_factor
                        x -= next_spacing
                else:  
                    while x < VP[0] - 1:
                        depth_lines.append(x)
                        dist_from_vp = abs(x - VP[0])
                        scale_factor = dist_from_vp / abs(start_x - VP[0])
                        next_spacing = cell_size * scale_factor
                        x += next_spacing


            if horizontal:
                x_positions = []
                num_columns = int(image_width / cell_size)
                for i in range(num_columns + 1):
                    x_positions.append(i * cell_size)
                for i in range(1, num_columns//2 + 1):
                    x_positions.append(-i * cell_size)
                for i in range(1, num_columns//2 + 1):
                    x_positions.append(image_width + i * cell_size)
                x_positions.sort()
                
                for i in range(len(depth_lines) - 1):
                    y_top = depth_lines[i]
                    y_bottom = depth_lines[i + 1]
                    y_center = (y_top + y_bottom) / 2
                    
                    for j in range(len(x_positions) - 1):
                        x_left = x_positions[j]
                        x_right = x_positions[j + 1]
                        
                        if VP[1] != start_y:
                            t_left = (y_center - start_y) / (VP[1] - start_y)
                            x_left_intersect = x_left + t_left * (VP[0] - x_left)
                            
                            t_right = (y_center - start_y) / (VP[1] - start_y)
                            x_right_intersect = x_right + t_right * (VP[0] - x_right)
                            
                            x_cell_center = (x_left_intersect + x_right_intersect) / 2
                            
                            if 0 <= x_cell_center <= image_width and 0 <= y_center <= image_height:
                               
                                x_left_clamped = max(0, min(image_width, x_left_intersect))
                                x_right_clamped = max(0, min(image_width, x_right_intersect))
                                y_top_clamped = max(0, min(image_height, y_top))
                                y_bottom_clamped = max(0, min(image_height, y_bottom))
                                cell_width = abs(x_right_clamped - x_left_clamped)
                                cell_height = abs(y_bottom_clamped - y_top_clamped)
                                cell_area = cell_width * cell_height
                                min_area = 200
                                if cell_width < 80 or cell_height < 80:
                                    min_area = 500 
                                if cell_area > min_area:
                                    cell_positions.append((x_cell_center, y_center, cell_width, cell_height))
                                else:
                                    break
                  
            else: 
                y_positions = []
                num_rows = int(image_height / cell_size)
                for i in range(num_rows + 1):
                    y_positions.append(i * cell_size)
                for i in range(1, num_rows//2 + 1):
                    y_positions.append(-i * cell_size)
                for i in range(1, num_rows//2 + 1):
                    y_positions.append(image_height + i * cell_size)
                y_positions.sort()
                for i in range(len(depth_lines) - 1):
                    x_left = depth_lines[i]
                    x_right = depth_lines[i + 1]
                    x_center = (x_left + x_right) / 2
                    
                    for j in range(len(y_positions) - 1):
                        y_top = y_positions[j]
                        y_bottom = y_positions[j + 1]
                        
                        if VP[0] != start_x:
                            t_top = (x_center - start_x) / (VP[0] - start_x)
                            y_top_intersect = y_top + t_top * (VP[1] - y_top)
                            
                            t_bottom = (x_center - start_x) / (VP[0] - start_x)
                            y_bottom_intersect = y_bottom + t_bottom * (VP[1] - y_bottom)
                            
                            y_cell_center = (y_top_intersect + y_bottom_intersect) / 2
                            
                            if 0 <= y_cell_center <= image_height and 0 <= x_center <= image_width:
                              
                                x_left_clamped = max(0, min(image_width, x_left))
                                x_right_clamped = max(0, min(image_width, x_right))
                                y_top_clamped = max(0, min(image_height, y_top_intersect))
                                y_bottom_clamped = max(0, min(image_height, y_bottom_intersect))
                               
                                cell_width = abs(x_right_clamped - x_left_clamped)
                                cell_height = abs(y_bottom_clamped - y_top_clamped)
                                cell_area = cell_width * cell_height
                                min_area = 200
                                if cell_width < 80 or cell_height < 80:
                                    min_area = 500  
                                if cell_area > min_area:
                                    cell_positions.append((x_center, y_cell_center, cell_width, cell_height))
                                else:
                                    break
            return cell_positions
       

        def place_objects_grid(self):
          
            mode = random.choice(["top", "bottom", "left", "right"])
            VP_mode = random.choice(["close", "end"])
            cell_size = random.randint(100, 200)
            vp_distance_factor = random.uniform(0.2, 0.5)  
            grid_positions = self.get_grid_positions(self.bg_w, self.bg_h, cell_size, mode, VP_mode, vp_distance_factor)
            grid_positions = grid_positions[:self.num_obj+1]
            grid_positions = grid_positions[::-1]
            print(f"Grid positions generated: {len(grid_positions)} cells")
            objects_to_place = []
            for i in range(self.num_obj):
                image_obj, obj_type = self._get_random_object()
                if image_obj is None:
                    print(f"Warning: No more images available for {obj_type} objects")
                    continue
                objects_to_place.append((image_obj, obj_type, i))
            placed = 0
            for i in range(len(objects_to_place)):
                image_obj, obj_type, obj_index = objects_to_place[i]
                if placed >= self.num_obj:
                    break
                if len(grid_positions) <= i:
                    print(f"out of range: {i} >= {len(grid_positions)}")
                    break
                position = grid_positions[i]
               
                x_center, y_center, cell_width, cell_height = position
                
                scale_factor = 0.8 + random.uniform(-0.1, 0.3)  
                target_width = int(cell_width * scale_factor)
                target_height = int(cell_height * scale_factor)
                img = self.cut_off(image_obj.get_masked())
                img_ratio = img.width / img.height
                cell_ratio = target_width / target_height
                
                if img_ratio > cell_ratio:
                    new_width = target_width
                    new_height = int(target_width / img_ratio)
                else:
                    new_height = target_height
                    new_width = int(target_height * img_ratio)
                new_size = (new_width, new_height)
                if new_width <= 0 or new_height <= 0:
                    print(f"Skipping object {i} due to too small size after scaling: {img.size}")
                    continue
                angle = random.randint(-10, 10)
                
                img = img.resize(new_size, Image.BILINEAR)
                img = img.rotate(angle, expand=True, resample=Image.BILINEAR)
                if img.size[0] < 15 or img.size[1] < 15:
                    print(f"Skipping object {i} due to too small size after scaling: {img.size}")
                    continue
                if img.mode != 'RGBA':
                    img = img.convert('RGBA')
                paste_x = int(x_center - img.width / 2)
                paste_y = int(y_center - img.height / 2)
                paste_x = max(0, min(paste_x, self.bg_w - img.width))
                paste_y = max(0, min(paste_y, self.bg_h - img.height))
                x = int(paste_x)
                y = int(paste_y)

                alpha = img.getchannel('A')  
                alpha_np = np.array(alpha)
                threshold = 50   
                binary_mask = alpha_np > threshold
                distance_depth = 0.0  
                obj_index = i 
                placement = {
                    'image_obj': image_obj,
                    'obj_type': obj_type,
                    'transformed_img': img,
                    'transformed_mask': binary_mask,
                    'angle': angle,
                    'position': (x, y),  
                    'depth': distance_depth,  
                    'obj_index': obj_index
                }
                # Place the object
                self._place_single_object(placement, len(self.placed_objects))
                placed += 1

                
        def place_objects(self):
            """Place objects layer by layer, updating visibility constraints as we go"""
            if self.enable_3d_perspective:

                self._place_objects_by_layers()
            elif self.enable_grid_placement:
                self.place_objects_grid()
            else:
                self._place_objects_2d()

        def _place_objects_by_layers(self):
            """Place objects layer by layer from far to near, updating visibility as we go"""
            objects_to_place = []
            
            for i in range(self.num_obj):
                image_obj, obj_type = self._get_random_object()
                if image_obj is None:
                    print(f"Warning: No more images available for {obj_type} objects")
                    continue
                objects_to_place.append((image_obj, obj_type, i))
            
            print(f"Total objects to place: {len(objects_to_place)} across {self.depth_layers} layers")
            print(f"Perspective intensity: {'High (far feeling)' if self.depth_layers > 20 else 'Medium' if self.depth_layers > 10 else 'Low (close feeling)'}")
            
            layer_distributions = self._generate_layer_distribution(len(objects_to_place))
            
            placed_count = 0
            place_in_last_layer = 0 
            for layer in range(self.depth_layers):
                if self.depth_layers == 1:
                    depth = 0.5  
                else:
                    depth = layer / (self.depth_layers - 1)  
                num_objects_this_layer = layer_distributions[layer]
                if layer == self.depth_layers - 1:
                    num_objects_this_layer += place_in_last_layer 
                layer_objects = objects_to_place[placed_count:placed_count + num_objects_this_layer]
                placed_count += num_objects_this_layer
                
  
                if len(layer_objects) == 0:
                    continue
                
                print(f"Placing layer {layer + 1}/{self.depth_layers} (depth {depth:.2f}) with {len(layer_objects)} objects")
 
                for image_obj, obj_type, obj_index in layer_objects:
                    placed = self._place_single_object_in_layer(image_obj, obj_type, obj_index, depth)
                    place_in_last_layer += 1 if placed else 0
                    if not placed:
                        break

        def _generate_layer_distribution(self, total_objects: int) -> List[int]:
            """Generate realistic object distribution across layers with randomness"""
            distribution = [0] * self.depth_layers
            base_weights = []
            for layer in range(self.depth_layers):
                depth = layer / max(1, self.depth_layers - 1) if self.depth_layers > 1 else 0.5
                
                if depth < 0.3:  
                    base_weight = random.uniform(0.2, 0.6)  
                elif depth < 0.7: 
                    base_weight = random.uniform(0.8, 1.2)  
                else:  
                    base_weight = random.uniform(1.0, 1.8)  

                base_weights.append(base_weight)
 
            total_weight = sum(base_weights)
            normalized_weights = [w / total_weight for w in base_weights]
            for obj_idx in range(total_objects):
                layer = np.random.choice(self.depth_layers, p=normalized_weights)
                distribution[layer] += 1
 
            print(f"Layer distribution: {distribution} (total: {sum(distribution)})")
            return distribution

        def _calculate_layer_distance_constraint(self, depth: float) -> float:
            """Calculate distance constraint based on layer count and depth"""
            canvas_diagonal = math.sqrt(self.bg_w**2 + self.bg_h**2)

            if self.depth_layers <= 5:  
                base_scale = 0.6  
            elif self.depth_layers <= 20:  
                base_scale = 0.8  
            elif self.depth_layers <= 50:  
                base_scale = 1.0  
            else:  
                base_scale = 1.2  
            
            if depth <= 0.2:  
                depth_factor = 0.1
            elif depth <= 0.4:  
                depth_factor = 0.25
            elif depth <= 0.6:  
                depth_factor = 0.5
            elif depth <= 0.8:  
                depth_factor = 0.75
            else:  
                depth_factor = 1.0
            
            final_scale = base_scale * depth_factor
            max_distance = canvas_diagonal * final_scale
            
            return max_distance

        def _place_single_object_in_layer(self, image_obj, obj_type: str, obj_index: int, depth: float,):
            """Place a single object within a specific depth layer"""
            
            base_transformed_img, base_transformed_mask, angle = self._get_transformed_object(
                self.cut_off(image_obj.get_masked()), 0.5, None  
            )
            
            valid_positions = self._generate_layer_positions(base_transformed_mask, depth, None)
            
            best_position = None
            best_score = -1
            best_transformed_data = None
            positions_tried = 0
            visibility_rejections = 0
            overlap_rejections = 0
            
            for x, y in valid_positions:
                positions_tried += 1
                vp_x, vp_y = self.vanishing_point
                obj_center_x = x + base_transformed_img.size[0] // 2
                obj_center_y = y + base_transformed_img.size[1] // 2
                distance_from_vp = math.sqrt((obj_center_x - vp_x)**2 + (obj_center_y - vp_y)**2)
                max_distance = math.sqrt(self.bg_w**2 + self.bg_h**2)
                distance_depth = distance_from_vp / max_distance
                
                final_img, final_mask, final_angle = self._get_transformed_object(
                    self.cut_off(image_obj.get_masked()), distance_depth, (x, y)
                )
                
                overlap = self._calculate_pixel_overlap(final_mask, (x, y))
                if overlap > self.max_overlap_percent:
                    overlap_rejections += 1
                    continue
                
                if not self._check_visibility_constraints(final_mask, (x, y)):
                    visibility_rejections += 1
                    continue
                best_position = (x, y)
                best_transformed_data = (final_img, final_mask, final_angle, distance_depth)
                break
  
            if best_position is not None and best_transformed_data is not None:
                x, y = best_position
                transformed_img, final_mask, final_angle, distance_depth = best_transformed_data
                
   
                vp_x, vp_y = self.vanishing_point
                obj_center_x = x + transformed_img.size[0] // 2
                obj_center_y = y + transformed_img.size[1] // 2
                distance_from_vp = math.sqrt((obj_center_x - vp_x)**2 + (obj_center_y - vp_y)**2)
               
                placement = {
                    'image_obj': image_obj,
                    'obj_type': obj_type,
                    'transformed_img': transformed_img,
                    'transformed_mask': final_mask,
                    'angle': final_angle,
                    'position': (x, y),
                    'depth': distance_depth,  
                    'obj_index': obj_index
                }
                self._place_single_object(placement, len(self.placed_objects))
                return True  
            else:
                print(f"  Warning: Not placed object {obj_index + 1}, R: {overlap_rejections}, V: {visibility_rejections}, tried {positions_tried} positions")
                return False

        def _generate_layer_positions(self, mask: np.ndarray, depth: float, _unused=None) -> List[Tuple[int, int]]:
            img_w, img_h = mask.shape[1], mask.shape[0]
            vp_x, vp_y = self.vanishing_point
            canvas_diagonal = math.hypot(self.bg_w, self.bg_h)

            layer_index = int(depth * (self.depth_layers - 1)) if self.depth_layers > 1 else 0
            circle_scale = (layer_index + 1) / self.depth_layers if self.depth_layers > 1 else 1.0
            max_radius = canvas_diagonal * circle_scale

            positions = []
            if depth >= 1.0 or layer_index == self.depth_layers - 1:
                grid_step = max(8, min(img_w, img_h) // 2)
                for x in range(0, self.bg_w - img_w + 1, grid_step):
                    for y in range(0, self.bg_h - img_h + 1, grid_step):
                        positions.append((x, y))
                random.shuffle(positions)
                print(f"    Final Layer: full image coverage with {len(positions)} positions")
                return positions[:300]  
            num_samples = 300
            for _ in range(num_samples):
                angle = random.uniform(0, 2 * math.pi)
                
                r = max_radius * math.sqrt(random.uniform(0, 1))

                x = int(vp_x + r * math.cos(angle) - img_w // 2)
                y = int(vp_y + r * math.sin(angle) - img_h // 2)

                x = max(0, min(x, self.bg_w - img_w))
                y = max(0, min(y, self.bg_h - img_h))

                positions.append((x, y))

            print(f"    Layer {depth:.2f}: Scattered radial positions with {len(positions)} points, max_radius={max_radius:.1f}")
            random.shuffle(positions)
            return positions


        def _generate_layer_positions(self, mask: np.ndarray, depth: float, _unused=None) -> List[Tuple[int, int]]:
            img_w, img_h = mask.shape[1], mask.shape[0]
            vp_x, vp_y = self.vanishing_point
            canvas_diagonal = math.hypot(self.bg_w, self.bg_h)

            layer_index = int(depth * (self.depth_layers - 1)) if self.depth_layers > 1 else 0
            circle_scale = (layer_index + 1) / self.depth_layers if self.depth_layers > 1 else 1.0
            max_distance_from_vp = canvas_diagonal * circle_scale

            positions = []
            if depth >= 1.0 or layer_index == self.depth_layers - 1:
                grid_step = max(8, min(img_w, img_h) // 2)
                for x in range(0, self.bg_w - img_w + 1, grid_step):
                    for y in range(0, self.bg_h - img_h + 1, grid_step):
                        positions.append((x, y))
                random.shuffle(positions)
                print(f"    Final Layer: full image coverage with {len(positions)} positions")
                return positions[:300]  
            for _ in range(300):  
                angle = random.uniform(0, 2 * math.pi)
                r = max_distance_from_vp * math.sqrt(random.uniform(0, 1))  
                x = int(vp_x + r * math.cos(angle) - img_w // 2)
                y = int(vp_y + r * math.sin(angle) - img_h // 2)

                x = max(0, min(x, self.bg_w - img_w))
                y = max(0, min(y, self.bg_h - img_h))

                positions.append((x, y))

            random.shuffle(positions)
            return positions

        def _generate_layer_positions_old(self, mask: np.ndarray, depth: float, _unused=None) -> List[Tuple[int, int]]:
         
            img_w, img_h = mask.shape[1], mask.shape[0]
            vp_x, vp_y = self.vanishing_point
            min_x, max_x = 0, max(1, self.bg_w - img_w)
            min_y, max_y = 0, max(1, self.bg_h - img_h)

            canvas_diagonal = math.sqrt(self.bg_w**2 + self.bg_h**2)
            
            if self.depth_layers == 1:
                max_distance_from_vp = canvas_diagonal
            else:
                layer_index = int(depth * (self.depth_layers - 1))
                
                circle_scale = (layer_index + 1) / self.depth_layers  
                max_distance_from_vp = canvas_diagonal * circle_scale
            
            positions = []
            max_attempts = 300 
            
            attempts = 0
            while len(positions) < 300 and attempts < max_attempts: 
                attempts += 1
                
                if False and depth < 0.3: # comment out for now
                   
                    angle = random.uniform(0, 2 * math.pi)
                    distance = random.uniform(0, max_distance_from_vp * 0.7)  
                    
                    x = int(vp_x + distance * math.cos(angle) - img_w // 2)
                    y = int(vp_y + distance * math.sin(angle) - img_h // 2)
            
                    x = max(min_x, min(x, max_x))
                    y = max(min_y, min(y, max_y))
                else:
                    x = random.randint(min_x, max_x)
                    y = random.randint(min_y, max_y)
                
                obj_center_x = x + img_w // 2
                obj_center_y = y + img_h // 2
                distance_from_vp = math.sqrt((obj_center_x - vp_x)**2 + (obj_center_y - vp_y)**2)
                
                if distance_from_vp <= max_distance_from_vp:
                    positions.append((x, y))
     
            print(f"    Layer {depth:.2f}: Circle 0-{max_distance_from_vp:.0f}px, generated {len(positions)} positions")
      
            random.shuffle(positions)
            return positions

        def _place_objects_2d(self):
            """Fallback 2D placement when 3D perspective is disabled"""
            for i in range(self.num_obj):
                image_obj, obj_type = self._get_random_object()
                if image_obj is None:
                    print(f"Warning: No more images available for {obj_type} objects")
                    continue
                
                transformed_img, transformed_mask, angle = self._get_transformed_object(
                    self.cut_off(image_obj.get_masked())
                )
                
                pos = self._generate_valid_position_2d(transformed_mask)
                
                if pos is None:
                    print(f"Warning: Could not place {obj_type} object {i+1}")
                    continue
                
                x, y = pos
                placement = {
                    'image_obj': image_obj,
                    'obj_type': obj_type,
                    'transformed_img': transformed_img,
                    'transformed_mask': transformed_mask,
                    'angle': angle,
                    'position': (x, y),
                    'depth': 0.5,  
                    'obj_index': i
                }
                self._place_single_object(placement, len(self.placed_objects))

    

        def _place_single_object(self, placement: dict, idx: int):
            """Place a single object on the canvas"""
            image_obj = placement['image_obj']
            obj_type = placement['obj_type']
            transformed_img = placement['transformed_img']
            transformed_mask = placement['transformed_mask']
            angle = placement['angle']
            x, y = placement['position']
            depth = placement['depth']
            
            bb_box = self.get_bb_boxes(transformed_mask, x, y)
            obj_id = self.next_obj_id
            self.next_obj_id += 1
            
            visible_area = np.sum(transformed_mask)
            self.original_areas[obj_id] = visible_area
            self.current_visible_areas[obj_id] = visible_area
            blur_radius = self._get_depth_blur_radius(depth) if self.enable_3d_perspective else self.edge_blur_radius
            blurred_img = self._apply_edge_blur(transformed_img, blur_radius)
            alpha_mask = blurred_img.split()[-1]
            if self.enable_3d_perspective and False:
                blurred_img = self._apply_atmospheric_perspective(blurred_img, depth)
                alpha_mask = blurred_img.split()[-1]  
            
            self.background.paste(blurred_img, (x, y), alpha_mask)
            
            if self.enable_3d_perspective:
                self._update_depth_map(transformed_mask, (x, y), depth)
            
            self._update_occupancy(transformed_mask, (x, y), obj_id)
            
            self.placed_objects.append({
                'id': obj_id,
                'color': image_obj.get_color(),
                'category': image_obj.get_category(),
                'super_category': image_obj.get_super_category(),
                'position': (x, y),
                'type': obj_type,
                'image': transformed_img,
                'scale': transformed_img.size[0],
                'rotation': angle,
                'mask': transformed_mask,
                'bb_box': bb_box,
                'true_bb_box': self.get_true_bb_box(transformed_mask, x, y, obj_id),
                'depth': depth  # Store depth information
            })

        def _update_depth_map(self, mask: np.ndarray, position: Tuple[int, int], depth: float):
            """Update the depth map with object depth information"""
            x, y = position
            img_w, img_h = mask.shape[1], mask.shape[0]

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(self.bg_w, x + img_w)
            y2 = min(self.bg_h, y + img_h)

            if x1 >= x2 or y1 >= y2:
                return

            mask_region = mask[(y1-y):(y2-y), (x1-x):(x2-x)]
            current_depth = self.depth_map[y1:y2, x1:x2]
            update_mask = mask_region & ((current_depth == 0) | (depth > current_depth))
            self.depth_map[y1:y2, x1:x2][update_mask] = depth

        def _apply_atmospheric_perspective(self, img: Image.Image, depth: float) -> Image.Image:
            """Apply atmospheric perspective effects (distant objects are hazier/bluer)"""
            if depth < 0.3: 
                return img
            
            img_array = np.array(img)
            
            haze_strength = (1.0 - depth) * 0.3  
            haze_color = np.array([200, 210, 220, 0])  
            if haze_strength > 0:
              
                img_array = img_array.astype(np.float32)
                img_array[:, :, :3] = img_array[:, :, :3] * (1 - haze_strength) + haze_color[:3] * haze_strength
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            
            return Image.fromarray(img_array, mode='RGBA')
        
        def cut_off(self,img_or_mask):
            if img_or_mask.mode == 'RGBA':
                alpha = img_or_mask.split()[-1]
                bbox = alpha.getbbox()
            else:
                bbox = img_or_mask.getbbox()
            if bbox:
                return img_or_mask.crop(bbox)
            else:
               
                return img_or_mask
        def get_bb_boxes(self,transformed_mask,x,y):
          mask_indices = np.argwhere(transformed_mask)
          if mask_indices.size > 0:
              min_y, min_x = mask_indices.min(axis=0)
              max_y, max_x = mask_indices.max(axis=0)
            
              x_min, y_min = x + min_x, y + min_y
              x_max, y_max = x + max_x, y + max_y
              bbox = (x_min, y_min, x_max, y_max)
          else:
              bbox = (x, y, x, y) 
          return bbox

        def get_true_bb_box(self, mask: np.ndarray, x: int, y: int, obj_id: int = -1) -> Tuple[int, int, int, int]:
          visible_pixels = np.zeros_like(mask, dtype=bool)
          img_h, img_w = mask.shape
          x1 = max(0, x)
          y1 = max(0, y)
          x2 = min(self.bg_w, x + img_w)
          y2 = min(self.bg_h, y + img_h)

          if x1 >= x2 or y1 >= y2:
              return (x, y, x, y)  
          mask_region = mask[(y1-y):(y2-y), (x1-x):(x2-x)]
          
          if obj_id > 0:  
              seg_region = self.segmentation_map[y1:y2, x1:x2]
              visible_pixels_region = (seg_region == obj_id)
          else:  
              seg_region = self.segmentation_map[y1:y2, x1:x2]
              visible_pixels_region = (seg_region == 0) & mask_region
          
          visible_pixels[(y1-y):(y2-y), (x1-x):(x2-x)] = visible_pixels_region
          rows = np.any(visible_pixels, axis=1)
          cols = np.any(visible_pixels, axis=0)
          
          if not np.any(rows) or not np.any(cols):
              return (x, y, x, y)  
          y_min, y_max = np.where(rows)[0][[0, -1]]
          x_min, x_max = np.where(cols)[0][[0, -1]]
          
          true_bbox = (
              x + x_min,  # x_min
              y + y_min,  # y_min
              x + x_max,   # x_max
              y + y_max    # y_max
          )
          
          return true_bbox
      

        def get_annotations(self):
          annotations = []
          for obj in self.placed_objects:
                obj_id = obj['id']
                x, y = obj['position']
                mask = obj['mask']
           
                full_mask = np.zeros((self.bg_h, self.bg_w), dtype=bool)
                full_visible_mask = np.zeros((self.bg_h, self.bg_w), dtype=bool)
                
                img_h, img_w = mask.shape
                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(self.bg_w, x + img_w)
                y2 = min(self.bg_h, y + img_h)
                
                if x1 < x2 and y1 < y2:
                    object_mask_region = mask[(y1-y):(y2-y), (x1-x):(x2-x)]
                    full_mask[y1:y2, x1:x2] = object_mask_region
                    full_visible_mask = (self.segmentation_map == obj_id)
             
                true_bbox = self._mask_to_bbox(full_visible_mask)
                
                annon = {
                    obj_id: {
                        'bb_box': obj['bb_box'],
                        'true_bb_box': true_bbox,
                        'segmetation': full_visible_mask,  
                        'visibility_pct': (np.sum(full_visible_mask) / np.sum(full_mask) * 100) if np.sum(full_mask) > 0 else 0,
                        'category': obj['category'],
                        'super_category': obj['super_category'],
                        'color': obj['color'],
                        'type': obj['type'],
                        
                    }
                }
                annotations.append(annon)
         
          return annotations

        def _mask_to_bbox(self, mask: np.ndarray) -> Tuple[int, int, int, int]:
            """Convert a mask to bounding box coordinates"""
            rows = np.any(mask, axis=1)
            cols = np.any(mask, axis=0)
            
            if not np.any(rows) or not np.any(cols):
                return (0, 0, 0, 0)  # Empty mask
            
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            
            return (x_min, y_min, x_max, y_max)
        

        def status_visibility(self):
          """
          Prints visibility statistics for all placed objects:
          - Percentage of each object's pixels that are still visible
          - Total visible area for positive vs negative objects
          - Overall visibility metrics
          """
          total_visible_pixels = 0
          total_object_pixels = 0
          positive_visible = 0
          positive_total = 0
          negative_visible = 0
          negative_total = 0
          visibility_pos = {}
          visibility_neg = {}
          
          print("\n=== OBJECT VISIBILITY STATISTICS ===")
          print(f"{'ID':<5} {'Type':<10} {'Original':<8} {'Current':<8} {'Visible':<8} {'Visibility %':<12}")
          print("-" * 65)
          
          for obj in self.placed_objects:
              obj_id = obj['id']
              obj_type = obj['type']
              
              # Get visibility from tracked areas
              original_area = self.original_areas.get(obj_id, 0)
              current_visible = self.current_visible_areas.get(obj_id, 0)
              
              # Update totals
              total_visible_pixels += current_visible
              total_object_pixels += original_area
              
              if obj_type == 'positive':
                  positive_visible += current_visible
                  positive_total += original_area
              else:
                  negative_visible += current_visible
                  negative_total += original_area

              visibility_pct = (current_visible / original_area * 100) if original_area > 0 else 0
              
              if obj_type == 'positive':
               visibility_pos[obj_id] = {
                   'original_area': original_area,
                   'current_visible': current_visible, 
                   'visibility_pct': visibility_pct
               }
              else:
               visibility_neg[obj_id] = {
                   'original_area': original_area,
                   'current_visible': current_visible,
                   'visibility_pct': visibility_pct
               }
                                         
          print("POSITIVE OBJECTS:")
          for obj_id, stats in visibility_pos.items():
            print(f"{obj_id:<5} {'positive':<10} {stats['original_area']:<8} {stats['current_visible']:<8} {stats['current_visible']:<8} {stats['visibility_pct']:.1f}%")
          
          print("NEGATIVE OBJECTS:")
          for obj_id, stats in visibility_neg.items():
            print(f"{obj_id:<5} {'negative':<10} {stats['original_area']:<8} {stats['current_visible']:<8} {stats['current_visible']:<8} {stats['visibility_pct']:.1f}%")
         
          total_visibility = (total_visible_pixels / total_object_pixels * 100) if total_object_pixels > 0 else 0
          positive_visibility = (positive_visible / positive_total * 100) if positive_total > 0 else 0
          negative_visibility = (negative_visible / negative_total * 100) if negative_total > 0 else 0
          
          print("\n=== SUMMARY ===")
          print(f"Total objects placed: {len(self.placed_objects)}")
          print(f"Positive objects visibility: {positive_visibility:.1f}% ({positive_visible}/{positive_total} pixels)")
          print(f"Negative objects visibility: {negative_visibility:.1f}% ({negative_visible}/{negative_total} pixels)")
          print(f"Overall visibility: {total_visibility:.1f}% ({total_visible_pixels}/{total_object_pixels} pixels)")
          print(f"Occupied canvas area: {np.sum(self.occupancy_map)}/{self.bg_w * self.bg_h} pixels ({np.sum(self.occupancy_map)/(self.bg_w * self.bg_h)*100:.1f}%)")
          print(f"Minimum visibility threshold: {self.min_visibility_percent}% and {self.max_overlap_percent} pixels")
        
        def _apply_edge_blur(self, img, radius=6):
            if img.mode != 'RGBA':
                img = img.convert("RGBA")
            radius = max(1.0, min(radius, 20.0))
            
            r, g, b, a = img.split()
            r = np.array(r, dtype=np.float32)
            g = np.array(g, dtype=np.float32)
            b = np.array(b, dtype=np.float32)
            a_np = np.array(a, dtype=np.float32) / 255.0

            r *= a_np
            g *= a_np
            b *= a_np
            ksize = int(radius * 2)
            if ksize % 2 == 0:
                ksize += 1  
            ksize = max(3, ksize)  
            a_blurred = cv2.GaussianBlur((a_np * 255).astype(np.uint8), (ksize, ksize), radius/3)
            a_blurred_f = a_blurred.astype(np.float32) / 255.0

            def safe_divide(c, alpha):
                epsilon = 1e-8
                return np.where(alpha > epsilon, c / (alpha + epsilon), 0)

            r = safe_divide(r, a_np)
            g = safe_divide(g, a_np)
            b = safe_divide(b, a_np)

            r = (r * a_blurred_f).clip(0, 255).astype(np.uint8)
            g = (g * a_blurred_f).clip(0, 255).astype(np.uint8)
            b = (b * a_blurred_f).clip(0, 255).astype(np.uint8)
            a_out = (a_blurred_f * 255).astype(np.uint8)

            rgba = np.stack([r, g, b, a_out], axis=-1)
            return Image.fromarray(rgba, mode='RGBA')
        

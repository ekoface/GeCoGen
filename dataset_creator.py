import json
from datetime import datetime
import os
import re
import random
import math
from imports import *
from image import IMAGE_OBJECT
from image_combo_2 import SET_COMB
import numpy as np
import json
from datetime import datetime
from scipy.ndimage import gaussian_filter, map_coordinates


class DATASET_CREATOR:
    def __init__(self, pipe,session, image_to_image_pipe, prompts,prompt_parts, background_prompts,visibility, num_boxes, distribution, max_overlap_percent, pos_neg_ratio, model_background=None):
      self.pipe = pipe
      self.session = session
      self.image_to_image_pipe = image_to_image_pipe
      self.prompts = prompts
      self.background_prompts = background_prompts
      self.prompt_parts = prompt_parts
      self.visibility = visibility
      self.num_boxes = num_boxes
      self.distribution = distribution
      self.max_overlap_percent = max_overlap_percent
      self.pos_neg_ratio = pos_neg_ratio
      self.dataset = {}
      self.images = []
      self.backgrounds = []
      self.annotations = []
      self.obj_to_id = self.generate_object_ids()
      self.objColorSuper_to_id = self.generate_object_ids_from_objColorSuper()
      self.image_id = 0
      self.back_org = []
      self.generated_images = {}
      self.set_images = {}
      self.model_background = model_background
      self.coco_dataset = {
            "info": {
                "description": "Generated synthetic dataset",
                "url": "",
                "version": "1.0",
                "year": datetime.now().year,
                "contributor": "Vid Koncilja",
                "date_created": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            "licenses": [{
                "id": 1,
                "name": "Academic Use",
                "url": ""
            }],
            "images": [],
            "annotations": [],
            "categories": self._create_categories(),
            "metadata": {
                "num_boxes": num_boxes,
                "distribution": "asymmetric_sampler_function",  # Just store a description
                "max_overlap_percent": max_overlap_percent,
                "pos_neg_ratio": pos_neg_ratio,
                "visibility": visibility,
                "prompts": prompts,
                "background_prompts": background_prompts
            }

        }
      self.annotation_id = 1

    def generate_images(self):
      for obj in self.prompts:
        image_pos = (IMAGE_OBJECT(self.pipe, self.session,None, {"color":obj[1] , "object": obj[0], "super_category": obj[2]},self.prompt_parts, None, None,model_background=self.model_background))#model_background=self.model_background))
        #display(image_pos.get_image())
        self.images.append(image_pos)
    def generate_backgrounds(self):
      for background in self.background_prompts:
        background = IMAGE_OBJECT(self.pipe, self.session,None, None,self.prompt_parts, None, background, model_background=self.model_background)
        self.backgrounds.append(background)
        self.back_org.append(background.get_image().copy())
    def generate_background(self, prompt):
        """
        Generate a background image based on the provided prompt.
        """
        background = IMAGE_OBJECT(self.pipe, self.session, None, None, self.prompt_parts, None, prompt, model_background=self.model_background)
        self.backgrounds.append(background)
        self.back_org.append(background.get_image().copy())
        return background 
    def generate_object_ids(self):
      obj_to_id = {}
      for obj in self.prompts:
        obj_to_id[obj] = len(obj_to_id) + 1
      return obj_to_id
    def generate_object_ids_from_objColorSuper(self):
        objColorSuper_to_id = {}
        for obj in self.prompts:
            obj_name, obj_color, super_category = obj
            objColorSuper_to_id[(obj_name, obj_color, super_category)] = len(objColorSuper_to_id) + 1
      
        print("Object Color Super to ID mapping:", objColorSuper_to_id)
        return objColorSuper_to_id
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
    def deform_mask(self, mask: Image.Image, percent: float = 3.0) -> Image.Image:
      """
      Apply random elastic deformation to a binary mask.
      `percent` controls how strong the deformation is (in % of image size).
      """
      if mask == None:
          raise ValueError("Mask cannot be None")
      mask_np = np.array(mask.convert('L')) / 255.0  
      h, w = mask_np.shape
      alpha = percent / 100 * min(h, w)  
      sigma = alpha * 0.5                

      dx = gaussian_filter((np.random.rand(h, w) * 2 - 1), sigma=sigma) * alpha
      dy = gaussian_filter((np.random.rand(h, w) * 2 - 1), sigma=sigma) * alpha
      x, y = np.meshgrid(np.arange(w), np.arange(h))
      indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
      deformed = map_coordinates(mask_np, indices, order=1, mode='reflect').reshape((h, w))
      binary_deformed = (deformed > 0.5).astype(np.uint8) * 255

      return Image.fromarray(binary_deformed).convert("L")




    def get_different_obj(self, image_obj, mask, percent, strength):
        if mask is None:
            print("Warning: Cannot perform inpainting on object with None mask")
            return image_obj  # Return the original object if no mask available
            
        deformed_mask = self.deform_mask(mask, percent)
        image = image_obj.get_image()
        output = self.image_to_image_pipe(
            prompt=f"realistic image of a {image_obj.get_color()} {image_obj.get_category()} on the white background",
            image=image,                    # original composite image
            mask_image=deformed_mask,          # white where object can change
            strength=strength,                   # controls how much to regenerate
            guidance_scale=5.0              # prompt influence
        ).images[0]
        
        prompt_info = {
            "color": image_obj.get_color(),
            "object": image_obj.get_category(), 
            "super_category": image_obj.get_super_category()
        }
        return_image = IMAGE_OBJECT(
            self.pipe, 
            self.session, 
            output,  # Use the generated image
            prompt_info,  # Pass the prompt info dict
            None,  # prompt_parts 
            None,  # original_id
            None,  # is_background
            model_background=self.model_background
            #self.model_background
        )
        return return_image

    def generate_different(self, image,mask, percent, strength, num_diff):
      images = []
      for i in range(num_diff):
          images.append(self.get_different_obj(image, mask, percent[i], strength[i]))

      new_images_images = []
      for i in range(len(images)):
          image = (IMAGE_OBJECT(self.pipe, self.session,images[i], None,self.prompt_parts, None, None))#,model_background=self.model_background))
          new_images_images.append(self.cut_off(image.get_masked()))
      return new_images_images
    
    def get_positives_similar(self,i, image, mask,percent,strengths,num_diff):
        strengths = []
        
        percent = []
        for k in range(num_diff):
          strengths.append(np.random.uniform(0.3, 0.5))
          percent.append(np.random.uniform(30, 50))
        positives = self.generate_different(image,mask,percent,strengths,num_diff)

        return positives

    def get_similar_images(self, num_new, pos_idx, neg_idx, positives, negatives, ratio_pos_neg, percent=None, strengths=None, original_len = None, positive_dataset = None, negative_dataset = None):
        if percent is None:
            percent = np.random.uniform(20, 30, size=num_new)
        if strengths is None:
            strengths = np.random.uniform(0.3, 0.4, size=num_new)
        

        num_new_positives = int(num_new * ratio_pos_neg)
        num_new_negatives = num_new - num_new_positives
  
        if len(positives) > 0 and num_new_positives > 0:
            if isinstance(pos_idx, tuple) and pos_idx[1]:  
                available_colors = list(positive_dataset.keys())
                objects_per_color = num_new_positives // len(available_colors)
                remainder = num_new_positives % len(available_colors)
                
                generated_count = 0
                for color_idx, color in enumerate(available_colors):
 
                    objects_for_this_color = objects_per_color
                    if color_idx < remainder:  
                        objects_for_this_color += 1
                    
                    color_sources = [obj for obj in positives if obj.get_color() == color and obj.get_mask() is not None][:original_len]
                    if not color_sources:
                        print(f"Warning: No valid source objects for color {color}")
                        continue
               
                    category = color_sources[0].get_category() if color_sources else "unknown"
                    super_category = color_sources[0].get_super_category() if color_sources else "unknown"
                    path = f"./images_org/{category}/"
                    index_er = len(positive_dataset[color])
                    for i in range(objects_for_this_color):
                        path = f"{path}{color}/{category}_{color}_{super_category}_{index_er}.png"
                        if generated_count >= num_new_positives:
                            break
                        source_obj = color_sources[i % len(color_sources)]
                        try:
                            new_obj = self.get_different_obj(source_obj, source_obj.get_mask(), 
                                                           percent[generated_count], strengths[generated_count])
                            positives.append(new_obj)
                            positive_dataset[color].append(new_obj)  
                           
                            new_obj.get_image().save(path)
                            index_er += 1
                         
                            generated_count += 1
                        except Exception as e:
                            print(f"Warning: Failed to generate positive variation for {color}: {e}")
            else:
           
                valid_positives = [obj for obj in positives if obj.get_mask() is not None][:original_len]
                instance = valid_positives[0] if valid_positives else None
                category = instance.get_category() if instance else "unknown"
                color = instance.get_color() if instance else "unknown"
                super_category = instance.get_super_category() if instance else "unknown"
                path = f"./images_org/{category}/{color}/" if valid_positives else "./images_org/unknown/"
                idx_er = len(positive_dataset[color]) if valid_positives else 0
                if len(valid_positives) == 0:
                    print("Warning: No valid positives with masks found, skipping positive generation.")
                else:
                    for i in range(num_new_positives):
                        source_obj = valid_positives[i % len(valid_positives)]
                        try:
                            new_obj = self.get_different_obj(source_obj, source_obj.get_mask(), percent[i], strengths[i])
                            positives.append(new_obj)
                            positive_dataset[color].append(new_obj) 
                            new_obj.get_image().save(f"{path}{category}_{color}_{super_category}_{idx_er}.png")
                            idx_er += 1
                        except Exception as e:
                            print(f"Warning: Failed to generate positive variation: {e}")
        
 
        if negatives is not None and len(negatives) > 0 and num_new_negatives > 0:
            if isinstance(neg_idx, tuple) and neg_idx[1]: 
                available_colors = list(negative_dataset.keys())
                objects_per_color = num_new_negatives // len(available_colors)
                remainder = num_new_negatives % len(available_colors)
                
                generated_count = 0
                
                for color_idx, color in enumerate(available_colors):
                    objects_for_this_color = objects_per_color
                    if color_idx < remainder:  
                        objects_for_this_color += 1
                    color_sources = [obj for obj in negatives if obj.get_color() == color and obj.get_mask() is not None][:original_len]
                    if not color_sources:
                        print(f"Warning: No valid source objects for color {color}")
                        continue
                    instance = color_sources[0] if color_sources else None
                    category = instance.get_category() if instance else "unknown"
                    color = instance.get_color() if instance else "unknown"
                    super_category = instance.get_super_category() if instance else "unknown"
                    path = f"./images_org/{category}/{color}/"
                    idx_er = len(negative_dataset[color])
                    for i in range(objects_for_this_color):
                        if generated_count >= num_new_negatives:
                            break
                        source_obj = color_sources[i % len(color_sources)]
                        try:
                            new_obj = self.get_different_obj(source_obj, source_obj.get_mask(), 
                                                           percent[num_new_positives + generated_count], 
                                                           strengths[num_new_positives + generated_count])
                            negatives.append(new_obj)
                            # save to the folder
                            new_obj.get_image().save(f"{path}{category}_{color}_{super_category}_{idx_er}.png")
                            negative_dataset[color].append(new_obj) 
                            idx_er += 1
                            generated_count += 1
                        except Exception as e:
                            print(f"Warning: Failed to generate negative variation for {color}: {e}")
            else:
                # Use single color approach
                actual_neg_idx = neg_idx[0] if isinstance(neg_idx, tuple) else neg_idx
                valid_negatives = [obj for obj in negatives if obj.get_mask() is not None][:original_len]
                instance = valid_negatives[0] if valid_negatives else None
                category = instance.get_category() if instance else "unknown"
                color = instance.get_color() if instance else "unknown"
                super_category = instance.get_super_category() if instance else "unknown"
                path = f"./images_org/{category}/{color}/" 
                index_er = len(negative_dataset[color]) if valid_negatives else 0
                if len(valid_negatives) == 0:
                    print("Warning: No valid negatives with masks found, skipping negative generation.")
                else:
                    for j in range(num_new_negatives):
                        source_obj = valid_negatives[j % len(valid_negatives)]
                        try:
                            new_obj = self.get_different_obj(source_obj, source_obj.get_mask(), 
                                                           percent[num_new_positives + j], 
                                                           strengths[num_new_positives + j])
                            negatives.append(new_obj)
                            negative_dataset[color].append(new_obj)  
                           
                            new_obj.get_image().save(f"{path}{category}_{color}_{super_category}_{index_er}.png")
                            index_er += 1
                        except Exception as e:
                            print(f"Warning: Failed to generate negative variation: {e}")
        
            
        return positives, negatives

    def generate_new(self, num_diff, idx, prompt_parts, colors=None):
        num_diff += 4
        positives = []
        obj = self.prompts[idx]
        color_objects_dict = {}
        all_positives = []
        if not os.path.exists("./images_org/"):
            os.makedirs("./images_org/")
        if not os.path.exists(f"./images_org/{obj[0]}/"):
            os.makedirs(f"./images_org/{obj[0]}/")
        
        if colors is None:
            if not os.path.exists(f"./images_org/{obj[0]}/{obj[1]}/"):
                os.makedirs(f"./images_org/{obj[0]}/{obj[1]}/")
            
            folder_path = f"./images_org/{obj[0]}/{obj[1]}/"
            existing_files = [f for f in os.listdir(folder_path) if f.endswith('.png')] if os.path.exists(folder_path) else []
            number_in_folder = len(existing_files)
            
            for existing_file in existing_files:
                try:
                    image_path = os.path.join(folder_path, existing_file)
                    image = Image.open(image_path)
                    
                    if self.objColorSuper_to_id.get((obj[0], obj[1], obj[2])) is None:
                        print(f"Adding existing category to objColorSuper_to_id: {obj[0]}, {obj[1]}, {obj[2]}")
                        self.objColorSuper_to_id[(obj[0], obj[1], obj[2])] = len(self.objColorSuper_to_id) + 1
                    
               
                except Exception as e:
                    print(f"Warning: Failed to load existing image {existing_file}: {e}")
            
            images_to_generate = max(0, num_diff - number_in_folder)
            print(f"Found {number_in_folder} existing images, need {num_diff}, generating {images_to_generate} more")
            if images_to_generate <= 10:
                images_to_generate = 0
            for i in range(images_to_generate):
                new_image = (IMAGE_OBJECT(self.pipe, self.session,None, {"color":obj[1] , "object": obj[0], "super_category": obj[2]},self.prompt_parts, None, None, model_background=self.model_background))#, model_background=self.model_background   ))
                if self.objColorSuper_to_id.get((obj[0], obj[1], obj[2])) is None:
                    print(f"Adding new category to objColorSuper_to_id: {obj[0]}, {obj[1]}, {obj[2]}")
                    self.objColorSuper_to_id[(obj[0], obj[1], obj[2])] = len(self.objColorSuper_to_id) + 1
                positives.append(new_image)
                filename_index = number_in_folder + i
                new_image.get_image().save(f"./images_org/{obj[0]}/{obj[1]}/{obj[0]}_{obj[1]}_{obj[2]}_{filename_index}.png")
       
           

        else:
            for colo in colors[idx]:
                if not os.path.exists(f"./images_org/{obj[0]}/{colo}/"):
                    os.makedirs(f"./images_org/{obj[0]}/{colo}/")
                
                folder_path = f"./images_org/{obj[0]}/{colo}/"
                existing_files = [f for f in os.listdir(folder_path) if f.endswith('.png')] if os.path.exists(folder_path) else []
                number_in_folder = len(existing_files)
                
                positives = []
                
                for existing_file in existing_files:
                    try:
                        image_path = os.path.join(folder_path, existing_file)
                        image = Image.open(image_path)
                        
                        if self.objColorSuper_to_id.get((obj[0], colo, obj[2])) is None:
                            print(f"Adding existing color variant to objColorSuper_to_id: {obj[0]}, {colo}, {obj[2]}")
                            self.objColorSuper_to_id[(obj[0], colo, obj[2])] = len(self.objColorSuper_to_id) + 1
                        

                    except Exception as e:
                        print(f"Warning: Failed to load existing image {existing_file}: {e}")
                
          
                images_to_generate = max(0, num_diff - number_in_folder)
                print(f"Color {colo}: Found {number_in_folder} existing images, need {num_diff}, generating {images_to_generate} more")
                if images_to_generate <= 10:
                    images_to_generate = 0
                for i in range(images_to_generate):
                  
                    new_image = (IMAGE_OBJECT(self.pipe, self.session,None, {"color":colo , "object": obj[0], "super_category":obj[2]},self.prompt_parts, None, None, model_background=self.model_background))
                    if self.objColorSuper_to_id.get((obj[0], colo, obj[2])) is None:
                        print(f"Adding new color variant to objColorSuper_to_id: {obj[0]}, {colo}, {obj[2]}")
                        self.objColorSuper_to_id[(obj[0], colo, obj[2])] = len(self.objColorSuper_to_id) + 1
                    
                    filename_index = number_in_folder + i
                    new_image.get_image().save(f"./images_org/{obj[0]}/{colo}/{obj[0]}_{colo}_{obj[2]}_{filename_index}.png")
                    
        return color_objects_dict    
    
   
    def create_set_images(self,prompt_parts,num_new,colors=None): 
        for idx in range(len(self.prompts)): 
            if idx not in self.set_images:
                self.set_images[idx] = {}  
            if prompt_parts is not None and num_new is not None:
                positives = self.generate_new(num_new,idx, prompt_parts,colors)
            else:
                original_color = self.prompts[idx][1] 
                print(f"Warning: Similarity-based generation not available without self.images for prompt {idx}")



    def get_obj_category(self, idx, colors=None):
        """
        Load all images for a given category from disk, organized by color.
        
        Args:
            idx: Index in self.prompts for the category
            colors: Optional list of specific colors to load. If None, loads all colors.
            
        Returns:
            Dict[str, List[IMAGE_OBJECT]]: Dictionary mapping color -> list of IMAGE_OBJECTs
        """
        obj_name = self.prompts[idx][0]  
        path_folder = f"./images_org/{obj_name}"
        positives_by_color = {}
        
   
        pattern = r"^(?P<category>[^_]+)_(?P<color>[^_]+)_(?P<super_category>[^_]+)_\d+\.png$"
        
        if not os.path.exists(path_folder):
            print(f"Warning: Folder {path_folder} does not exist")
            return positives_by_color
        
       
        for root, dirs, files in os.walk(path_folder):
            for file in files:
                if file.endswith(".png"):
                    color_from_path = os.path.basename(root)  
                    match = re.match(pattern, file)
                    if match:
                        components = match.groupdict()
                        file_color = components['color']
                        file_category = components['category']
                        file_super_category = components['super_category']
                    else:
                        file_color = color_from_path
                        file_category = obj_name
                        file_super_category = self.prompts[idx][2] 
                    if colors is not None and file_color not in colors:
                        continue
                    if file_color not in positives_by_color:
                        positives_by_color[file_color] = []
                    
                    try:
                        image_path = os.path.join(root, file)
                        image = Image.open(image_path)
                        
                        image_obj = IMAGE_OBJECT(
                            self.pipe, 
                            self.session, 
                            image, 
                            {
                                "color": file_color, 
                                "object": file_category, 
                                "super_category": file_super_category
                            },
                            self.prompt_parts, 
                            None, 
                            None, 
                            model_background=self.model_background
                        )
                        
                        if self.objColorSuper_to_id.get((file_category, file_color, file_super_category)) is None:
                            print(f"Adding loaded image category to objColorSuper_to_id: {file_category}, {file_color}, {file_super_category}")
                            self.objColorSuper_to_id[(file_category, file_color, file_super_category)] = len(self.objColorSuper_to_id) + 1
                        
                        positives_by_color[file_color].append(image_obj)
                        
                    except Exception as e:
                        print(f"Warning: Failed to load image {image_path}: {e}")
        
        print(f"Loaded category '{obj_name}' with colors: {list(positives_by_color.keys())}")
        for color, images in positives_by_color.items():
            print(f"  {color}: {len(images)} images")
        
        return positives_by_color
    
    def get_images_neglect_color(self, idx, colors=None):
        all_images = self.get_obj_category(idx, colors)
        
        all_images_list = []
        for color, images in all_images.items():
            all_images_list.extend(images)
        return all_images_list

    def generate_dataset(self,prompt_parts= None, num_new = None,colors=None, num_additionale=5):
      self.create_set_images(prompt_parts, num_new,colors) 
      back_idx = 0

      self.coco_dataset["categories"] = self._create_categories()
      back_path = "images_obj/back_s_Test/"
      number_of_images = len(self.prompts) * (len(self.prompts) - 1) / 2 * 3
      num_generated = 0
      print(f"Total number of images to generate: {len(self.prompts)}")
      if not os.path.exists(back_path):
        os.makedirs(back_path)
      for i in range(len(self.prompts)):
        positive_colors = colors[i] if colors is not None else None
        positives_dataset = self.get_obj_category(i,positive_colors)  
        for j in range(i+1,len(self.prompts)):
            negative_colors = colors[j] if colors is not None else None
            negative_dataset = self.get_obj_category(j,negative_colors)  
            for im in range(1):
                print(f"=" * 15 + " GENERATING IMAGE " + f"{num_generated}/{number_of_images}" + " " + "=" * 15)
                num_generated += 1
                center = int(self.distribution() * 1.4)
                deviation = random.randint(10, 25) 
                normal_distribution = (center, deviation)
                max_boxes = 1024 ** 2 / (center ** 2)  
                def get_num_boxes(center,deviation,packing_factor=1.2):
                    
                    first_color = next(iter(positives_dataset)) 
                    first_object = positives_dataset[first_color][0]
                    size_positive = first_object.get_image().size
                    first_color_neg = next(iter(negative_dataset)) 
                    first_object_neg = negative_dataset[first_color_neg][0]
                    size_negative = first_object_neg.get_image().size
                    
                    diagonal_positive = math.sqrt(size_positive[0]**2 + size_positive[1]**2)
                    scale_positive = center / diagonal_positive
                    new_size_positive = (int(size_positive[0] * scale_positive), int(size_positive[1] * scale_positive))
                    
                    diagonal_negative = math.sqrt(size_negative[0]**2 + size_negative[1]**2)
                    scale_negative = center / diagonal_negative
                    new_size_negative = (int(size_negative[0] * scale_negative), int(size_negative[1] * scale_negative))
                    
                    avg_area_with_padding = (new_size_positive[0] * new_size_positive[1] + new_size_negative[0] * new_size_negative[1]) / 2
                    avg_area_with_padding *= packing_factor 
                    return int(int((1024 * 1024) / avg_area_with_padding))
                
                max_boxes = get_num_boxes(center, deviation)

                normal_distribution = (center, deviation)
                num_boxes = int(np.random.normal(loc=max_boxes, scale=20))
                if num_boxes < 4:
                        num_boxes = 10
         
                pos_obj_name, pos_obj_color, super_category = self.prompts[i]
                neg_obj_name, neg_obj_color,super_category = self.prompts[j]
                pos_category_id = self.obj_to_id[self.prompts[i]]
                neg_category_id = self.obj_to_id[self.prompts[j]]
                back = self.generate_background(self.background_prompts[(back_idx + im) % len(self.background_prompts)]) 
                background_image = back.get_image()
                background_image.save(f"{back_path}{self.image_id}.png")
                back_idx += 1
                colors_pos = random.random() < 0.3
                colors_pos_neg = random.random() < 0.3
                all_positives = []
                all_negatives = []
               
                available_colors_pos = list(positives_dataset.keys())
                available_colors_neg = list(negative_dataset.keys())
                
                new_pos_neg_ratio = random.random()
                self.pos_neg_ratio = new_pos_neg_ratio 
                if colors_pos and len(available_colors_pos) > 1:
                    for color in available_colors_pos:
                        #print("color")
                        all_positives.extend(positives_dataset[color]) 
                else:
                    random_color = np.random.choice(available_colors_pos)
               
                    if len(positives_dataset[random_color]) < num_additionale:
                        print(random_color)
                    all_positives = positives_dataset[random_color]  
                if colors_pos_neg and len(available_colors_neg) > 1:
                    for color in available_colors_neg:
                        print(color)
                        all_negatives.extend(negative_dataset[color])
                else:
                    random_color = np.random.choice(available_colors_neg)
                    print(random_color)
                    all_negatives = negative_dataset[random_color]

                add_negatives = random.random() < 0.9
                print("!" * 15 , " add_negatives ", add_negatives, "!" * 15)
                if not add_negatives:
                    all_negatives = None
                    if len(all_positives) < num_boxes:
                        print(f"Not enough positive images for {len(all_positives)} vs {num_boxes}. Generating more.")
                        all_positives, all_negatives = self.get_similar_images(
                            num_new=num_boxes - len(all_positives),
                            pos_idx=(i, colors_pos),
                            neg_idx= (j, colors_pos_neg),
                            positives=all_positives,
                            negatives=None,
                            ratio_pos_neg=self.pos_neg_ratio,
                            percent=np.random.uniform(30, 40, size=num_boxes),
                            strengths=np.random.uniform(0.4, 0.55, size=num_boxes),
                            original_len = num_new,
                            positive_dataset = positives_dataset,
                            negative_dataset = negative_dataset
                        )
                elif len(all_positives) +1 < int(new_pos_neg_ratio) *num_boxes or len(all_negatives) + 1 < (1 - int(new_pos_neg_ratio)) * num_boxes: # and False: # commentd here
                    
                    print(f"Not enough images for {len(all_positives)} and {len(all_negatives)} vs {num_boxes} . Generating more.")
                    all_positives, all_negatives = self.get_similar_images(
                        num_new=num_boxes - len(all_positives) - len(all_negatives),
                        pos_idx=i,
                        neg_idx=j,
                        positives=all_positives,
                        negatives=all_negatives,
                        ratio_pos_neg=self.pos_neg_ratio,
                        percent=np.random.uniform(30, 40, size=num_boxes),
                        strengths=np.random.uniform(0.4, 0.55, size=num_boxes),
                        original_len = num_new,
                        positive_dataset = positives_dataset,
                        negative_dataset = negative_dataset
                        
                    )
                else:
                    print(f"Enough images for {len(all_positives)} and {len(all_negatives)} vs {num_boxes} and add_negatives: {add_negatives}")
     
                print("generating image with center:", center, "and num_boxes:", num_boxes , "and len positivs : ", len(all_positives), "and len negatives:", len(all_negatives) if all_negatives else "None", "and ratio:", self.pos_neg_ratio)
                self.pos_neg_ratio = random.random()  
                va  = random.random()
                vb = random.random()
                layers = int((num_boxes - 10) / (500 - 10) * 300)
                print("Using layers:", layers)
                layers = 10 if layers < 10 else layers
                print("=" * 50)
              
                grid_placement = random.random() < 0.05  
                if grid_placement:
                    combined_image = SET_COMB(
                        positive_images=all_positives,
                        negative_images=all_negatives,
                        background=back.get_image(),  
                        pos_neg_ratio=self.pos_neg_ratio,
                        num_obj=300,
                        max_overlap_percent=self.max_overlap_percent,
                        size_distribution=normal_distribution,
                        min_visibility_percent = self.visibility,
                        
                        random_sort=True,
                        enable_grid_placement = True
                    )
                else:
                     combined_image = SET_COMB(
                        positive_images=all_positives,
                        negative_images=all_negatives,
                        background=back.get_image(),  
                        pos_neg_ratio=self.pos_neg_ratio,
                        num_obj=num_boxes,
                        max_overlap_percent=self.max_overlap_percent,
                        size_distribution=normal_distribution,
                        min_visibility_percent = self.visibility,
                        
                        random_sort=True,
                        enable_3d_perspective=True,
                        vanishing_point=(va, vb),  
                        depth_layers= layers,  
                        perspective_strength=0.9,
                        depth_blur_strength=5.0,
                        size_depth_ratio=0.8
                    )

                combined_image.place_objects()
                combined_image.status_visibility() 
                img = combined_image.background
                image_info = {
                    "id": self.image_id,
                    "width": img.width,
                    "height": img.height,
                    "file_name": f"image_{self.image_id}.png",
                    "license": 1,
                    "date_captured": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "pos_object": pos_obj_name,
                    "neg_object": neg_obj_name,
                    "pos_color": pos_obj_color,
                    "neg_color": neg_obj_color,
                    "num_obj": len(combined_image.placed_objects)

                }
                self.coco_dataset["images"].append(image_info)

                raw_annotations = combined_image.get_annotations()  
                if not raw_annotations:
                        print(f"No annotations found for image {self.image_id}. Skipping.")
                        continue
                    
                different_objects = set() 
                for ann_dict in raw_annotations:
                        for obj_id, ann_data in ann_dict.items():
                            category = ann_data['category']
                            super_category = ann_data['super_category']
                            color = ann_data['color']
                            different_objects.add((category, color, super_category))
                for ann_dict in raw_annotations:
                    for obj_id, ann_data in ann_dict.items():
                        pos_obj_category = ann_data['category']
                        pos_obj_color = ann_data['color']
                        pos_obj_super_category = ann_data['super_category']
                        
                        pos_category_id = self.objColorSuper_to_id[(pos_obj_category, pos_obj_color, pos_obj_super_category)]
                        coco_ann = {
                            "id": self.annotation_id,
                            "image_id": self.image_id,
                            "category_id": pos_category_id,  # Only positive objects are annotated
                            "super_category": pos_obj_super_category,
                            "object_id": f"pos_{obj_id}",
                            "object_name": pos_obj_category,
                            "object_color": pos_obj_color,
                            "bbox": self._convert_bbox_to_coco(ann_data['bb_box']),
                            "area": self._calculate_area(ann_data['bb_box']),
                            "segmentation": self._convert_segmentation(ann_data['segmetation']),
                            "iscrowd": 0,
                            "true_bbox": self._convert_bbox_to_coco(ann_data['true_bb_box']),
                            "category": ann_data['category'],
                            "super_category": ann_data['super_category'],
                            "color": ann_data['color'],
                        }
                        self.coco_dataset["annotations"].append(coco_ann)
                        self.annotation_id += 1


                os.makedirs("./images_Test", exist_ok=True)
                img.save(os.path.join("./images_Test", image_info["file_name"]))
                self.dataset[self.image_id] = {
                    "image": None,  # img.copy(),
                    "objects_id_pos": pos_category_id,
                    "objects_id_neg": neg_category_id,
                    "annotations": raw_annotations
                }
                self.image_id += 1
                self.save_annotations_periodic("./", save_interval=100)
        
        self.coco_dataset["categories"] = self._create_categories()

    def _convert_bbox_to_coco(self, bbox):
        """Convert (x_min, y_min, x_max, y_max) to COCO [x,y,width,height] format"""
        x_min, y_min, x_max, y_max = bbox
        return [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)]

    def _calculate_area(self, bbox):
        """Calculate area from bounding box"""
        x_min, y_min, x_max, y_max = bbox
        return int((x_max - x_min) * (y_max - y_min))

    def _convert_segmentation(self, seg_mask):
        """Convert segmentation mask to optimized COCO polygon format
        
        This method properly handles:
        - Multiple separate components (split masks)
        - Holes within components  
        - Complex shapes with proper hierarchy
        
        Args:
            seg_mask: Binary numpy array (H, W) where True indicates object pixels
            
        Returns:
            List of polygons in COCO format with proper hole handling
        """
        if seg_mask.dtype == bool:
            mask_uint8 = seg_mask.astype(np.uint8) * 255
        else:
            mask_uint8 = seg_mask.astype(np.uint8) * 255
        contours, hierarchy = cv2.findContours(
            mask_uint8,
            cv2.RETR_CCOMP, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if not contours:
            return []
        polygons = []
        if hierarchy is not None:
            for i, contour in enumerate(contours):
                if contour.shape[0] < 3:  
                    continue
                
                next_sibling, prev_sibling, first_child, parent = hierarchy[0][i]
                epsilon = 0.001 * cv2.arcLength(contour, True)  
                simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
                polygon = simplified_contour.flatten().tolist()
                if len(polygon) > 200: 
                    epsilon = 0.005 * cv2.arcLength(contour, True)
                    simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
                    polygon = simplified_contour.flatten().tolist()
                
                if len(polygon) < 6: 
                    continue
                contour_area = cv2.contourArea(contour)
                if contour_area < 10:  
                    continue
                if parent == -1:  
                    polygons.insert(0, polygon)  
                else:  
                    polygons.append(polygon) 
        
        else:
            for contour in contours:
                if contour.shape[0] >= 3:
                    epsilon = 0.001 * cv2.arcLength(contour, True)
                    simplified_contour = cv2.approxPolyDP(contour, epsilon, True)
                    polygon = simplified_contour.flatten().tolist()    
                    if len(polygon) >= 6:  
                        contour_area = cv2.contourArea(contour)
                        if contour_area >= 10:  
                            polygons.append(polygon)
        
        return polygons

    def _create_categories(self):
        """Create COCO categories with additional metadata"""
        categories = []
        
        added_ids = set()
        
        for (obj_name, obj_color, obj_super_category), obj_id in self.objColorSuper_to_id.items():
            categories.append({
                "id": obj_id,
                "name": obj_name,
                "category": obj_name,
                "super_category": obj_super_category,
                "color": obj_color,
                "prompt_parts": self.prompt_parts
            })
            added_ids.add(obj_id)
        
        for idx, (obj_name, obj_color, obj_super_category) in enumerate(self.prompts):
            fallback_id = idx + 1
            if fallback_id not in added_ids:
                categories.append({
                    "id": fallback_id,
                    "name": obj_name,
                    "category": obj_name,
                    "super_category": obj_super_category,
                    "color": obj_color,
                    "prompt_parts": self.prompt_parts
                })
                added_ids.add(fallback_id)
        
        categories.sort(key=lambda x: x['id'])
        
        return categories
    
    def save_annotations_periodic(self, output_dir, save_interval=100):
        """Save annotations periodically to prevent data loss and manage memory"""
        if self.image_id % save_interval == 0:
            print(f"Saving annotations at image {self.image_id}...")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_folder = os.path.join("backups_Test")
            os.makedirs(backup_folder, exist_ok=True)
            backup_file = os.path.join(backup_folder, f"annotations_backup_{self.image_id}_{timestamp}.json")
            with open(backup_file, 'w') as f:
                json.dump(self.coco_dataset, f, indent=2)
            
            print(f"Backup saved: {backup_file}")
            
            main_file = os.path.join(output_dir, "annotations.json")
            with open(main_file, 'w') as f:
                json.dump(self.coco_dataset, f, indent=2)
            
            return True
        return False
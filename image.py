from imports import *
from torchvision import transforms
import os
from PIL import Image
from skimage import io
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageSegmentation
from torchvision.transforms.functional import normalize
import numpy as np
class IMAGE_OBJECT:
    def __init__(self, pipe,session, image, prompt_image,prompt_parts, negative_prompt,background, model_background): #model_background=None):
      """
      This class is used to store the image, promt, negative prompt.
      Arguments:
              image: The image.
              prompt: The prompt. object, color, background, etc.
              negative_prompt: The negative prompt.
      """
      self.pipe = pipe
      self.session = session
      self.image = image
      self.prompt = prompt_image
      self.background = background
      self.negative_prompt = negative_prompt
      self.prompt_parts = prompt_parts
      self._is_background = True if background is not None else False
      self.imgID = self.generate_image_ID()
      #self.SamModel = SAM("sam_b.pt").to("cuda")
      if self.image is None:
          self.generate_image()
      self.model_background = model_background

      self.masked_image =self.remove_background_better  ()  if not self._is_background else None

      self.mask = self.masked_image.split()[-1] if self.masked_image is not None else None
      
    def __str__(self):
      if self._is_background:
        return f"IMAGE ID: {self.imgID} | Background: {self.background}"
      else:
        image_representation = f"<{self.image.__class__.__name__} object at {hex(id(self.image))}>" if self.image else "None"
        return f"IMAGE ID: {self.imgID} | Image: {image_representation}, Prompt: {self.prompt}, Negative Prompt: {self.negative_prompt}"

    def __repr__(self):
      if self._is_background:
        return f"IMAGE_OBJECT(imgID='{self.imgID}', background='{self.background}')"
      else:
        return f"IMAGE_OBJECT(imgID='{self.imgID}', prompt={self.prompt}, negative_prompt='{self.negative_prompt}', image=...)" # Placeholder for image

    def generate_image_ID(self):
        base_id = ""

        if self._is_background:
            base_id += "bg_"
            if self.background:
               
                base_id += self.background.replace(" ", "_").lower()[:20] 
        else:
            base_id += "obj_"
            if self.prompt:
                if "color" in self.prompt:
                    base_id += self.prompt["color"].replace(" ", "_").lower()[:10] + "_"
                if "object" in self.prompt:
                    base_id += self.prompt["object"].replace(" ", "_").lower()[:10] + "_"
            if self.negative_prompt:
                 neg_prompt_hash = hashlib.md5(self.negative_prompt.encode()).hexdigest()[:6] 
                 base_id += f"neg_{neg_prompt_hash}_"

        timestamp = int(time.time() * 1000) 
        random_suffix = random.randint(1000, 9999) 

        unique_id = f"{base_id}_{timestamp}_{random_suffix}"
        unique_id = "".join(c for c in unique_id if c.isalnum() or c in ('_', '-')).rstrip('_')

        return unique_id

    def generate_image(self):
      if self.background is not None:
        self.image = self.generate_background()
      else:
        self.image = self.generate_object()

    def generate_background(self):
      negative_prompt = ""
      image = self.pipe(
          self.background,
          negative_prompt=negative_prompt,
          guidance_scale=3.5,             
          num_inference_steps=4,          
          height=1024,         
          width=1024 
      ).images[0]
      return image

    def generate_object(self):
      if not self.prompt_parts:
          prompt = (
              f"A single, only one {self.prompt['color']} {self.prompt['object']} "
              "centered in the middle of the image on the white background, studio background. A single object."
          )
      else:
          prompt = (
              self.prompt_parts['start'] + " " +
              self.prompt['color'] + " " +
              self.prompt['object'] + " " +
              self.prompt_parts['end']
          )

      negative_prompt = (
          "multiple objects, more than one object, more objects, not a single object, cut off, cropped, close up, out of frame, sketch, painting, "
          "reflection, shadow, text, watermark, duplicate, blur, noisy, cluttered, background object"
      )

      print("Prompt:", prompt)

      images = self.pipe(
          prompt,
          negative_prompt=negative_prompt,
          guidance_scale=4.0,          
          num_inference_steps=15,      
         
          height=512,         
          width=512,         
          num_images_per_prompt=1,   
      )
      return images.images[0]

    def get_image(self):
      new_image = self.image.copy()
      return new_image
    def get_prompt(self):
      return self.prompt
    def get_negative_prompt(self):
      return self.negative_prompt

    def get_id(self):
      return self.imgID
    def get_is_background(self):
      return self._is_background
    
    def get_category(self):
      if self._is_background:
          return "background"
      else:
          return self.prompt['object']
      
    def get_super_category(self):
      if self._is_background:
          return "background"
      else:
          #print(f"Prompt keys: {self.prompt.keys()}  and ", self.prompt['super_category'] if 'super_category' in self.prompt else "object")
          return self.prompt['super_category'] if 'super_category' in self.prompt else "object"
      
    def get_color(self):
      if self._is_background:
          return "background"
      else:
          return self.prompt['color'] if 'color' in self.prompt else "unknown_color"

    def get_masked(self):
      return self.masked_image
    def get_mask(self):
      return self.mask
    def get_true_size(self):

      masked_image = self.get_masked().copy()
      alpha = masked_image.split()[-1]
      alpha_np = np.array(alpha)
      non_zero = np.argwhere(alpha_np > 10)
      if non_zero.size == 0:
          return (0, 0)
      y_min_obj, x_min_obj = non_zero.min(axis=0)
      y_max_obj, x_max_obj = non_zero.max(axis=0)
      return (x_max_obj - x_min_obj, y_max_obj - y_min_obj)
    
    def remove_background_better(self, color_threshold=0.5):
        def preprocess_image(im: np.ndarray, model_input_size: list) -> torch.Tensor:
            if len(im.shape) < 3:
                im = im[:, :, np.newaxis]
           
            im_tensor = torch.tensor(im, dtype=torch.float32).permute(2,0,1)
            im_tensor = F.interpolate(torch.unsqueeze(im_tensor,0), size=model_input_size, mode='bilinear')
            image = torch.divide(im_tensor,255.0)
            image = normalize(image,[0.5,0.5,0.5],[1.0,1.0,1.0])
            return image

        def postprocess_image(result: torch.Tensor, im_size: list)-> np.ndarray:
            result = torch.squeeze(F.interpolate(result, size=im_size, mode='bilinear') ,0)
            ma = torch.max(result)
            mi = torch.min(result)
            result = (result-mi)/(ma-mi)
            im_array = (result*255).permute(1,2,0).cpu().data.numpy().astype(np.uint8)
            im_array = np.squeeze(im_array)
            return im_array
        def get_masked_new(image):
            orig_im = np.array(image.copy())
            orig_image = Image.fromarray(orig_im)
            orig_im_size = orig_im.shape[0:2]
            model_input_size = [1024, 1024]

            image_pre = preprocess_image(orig_im, model_input_size).to("cuda")
            result = self.model_background(image_pre)
            result_image = postprocess_image(result[0][0], orig_im_size)
            result_image = result_image.astype(np.uint8)
            mask = Image.fromarray(result_image).convert("L")
            orig_rgba = orig_image.convert("RGBA")
            np_orig = np.array(orig_rgba)
            np_mask = np.array(mask)
            np_orig[..., 3] = np_mask

            final_image = Image.fromarray(np_orig)
            return final_image
        
        def bgr_to_hsv(bgr):
          bgr = np.uint8([[bgr]])
          hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0][0]
          return hsv

        def percent_color_match(masked_region, target_color, threshold=0.3):
           
            hsv_img = cv2.cvtColor(masked_region, cv2.COLOR_BGR2HSV)
            non_black_mask = cv2.cvtColor(masked_region, cv2.COLOR_BGR2GRAY) > 0
            hsv_pixels = hsv_img[non_black_mask]

            if hsv_pixels.size == 0:
                return 0  
            def matches_color_hsv(hsv_val, color_name):
                color_ranges = {
                    "green": [(35, 40, 40), (85, 255, 255)],
                    "red": [(0, 50, 50), (10, 255, 255)],
                    "blue": [(100, 50, 50), (130, 255, 255)],
                    "yellow": [(20, 50, 50), (35, 255, 255)],
                    "black": [(0, 0, 0), (180, 255, 30)],
                    "white": [(0, 0, 221), (180, 30, 255)],
                    "orange": [(10, 50, 50), (25, 255, 255)],
                    "purple": [(130, 50, 50), (170, 255, 255)],
                    "pink": [(160, 50, 50), (180, 255, 255)],
                    "brown": [(10, 50, 50), (20, 255, 255)],
                    "gray": [(0, 0, 50), (180, 40, 255)],
                    "teal": [(90, 50, 50), (120, 255, 255)],
                    "beige": [(25, 50, 50), (35, 255, 255)],
                    "magenta": [(170, 50, 50), (180, 255, 255)],
                    "golden": [(10, 50, 50), (25, 255, 255)],
                    "silver": [(0, 0, 200), (180, 30, 255)],
                    "bronze": [(10, 50, 50), (20, 255, 255)],
                    "cyan": [(80, 50, 50), (100, 255, 255)],
                    "lime": [(40, 50, 50), (80, 255, 255)],
                    "magenta": [(140, 50, 50), (160, 255, 255)],
                    "turquoise": [(80, 50, 50), (100, 255, 255)],
                    "peach": [(10, 50, 50), (20, 255, 255)],
                    "lavender": [(130, 50, 50), (150, 255, 255)],
                }
                if color_name not in color_ranges:
                    return True
                lower, upper = color_ranges[color_name]
                return all(lower[i] <= hsv_val[i] <= upper[i] for i in range(3))

            match_count = sum(matches_color_hsv(hsv, target_color) for hsv in hsv_pixels)
           
            return match_count / len(hsv_pixels)


        img_no_bg = get_masked_new(self.image)
      
        if img_no_bg.mode != 'RGBA':
            img_no_bg = img_no_bg.convert('RGBA')
        soft_mask = np.array(img_no_bg.split()[-1].resize(self.image.size)).astype(np.float32) / 255.0


        binary_mask = (soft_mask > 0.05).astype(np.uint8) * 255
       
        if len(binary_mask.shape) > 2 and binary_mask.shape[2] == 4:
            binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_RGBA2GRAY)
        elif len(binary_mask.shape) > 2 and binary_mask.shape[2] == 3:
            binary_mask = cv2.cvtColor(binary_mask, cv2.COLOR_RGB2GRAY)

        contours, hierarchy = cv2.findContours(
            binary_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

        if contours and hierarchy is not None:
            hierarchy = hierarchy[0]
            min_area = 150
            image_np_bgr = cv2.cvtColor(np.array(self.image.copy().convert("RGB")), cv2.COLOR_RGB2BGR)

            sorted_contours = sorted(
                [(i, cv2.contourArea(contours[i]))
                for i, h in enumerate(hierarchy)
                if h[3] == -1 and cv2.contourArea(contours[i]) > min_area],
                key=lambda x: -x[1]
            )
            
            for idx, _ in sorted_contours:
                temp_mask = np.zeros_like(binary_mask)
                cv2.drawContours(temp_mask, contours, idx, 255, cv2.FILLED)

                masked_pixels = cv2.bitwise_and(image_np_bgr, image_np_bgr, mask=temp_mask)

                if percent_color_match(masked_pixels, self.prompt["color"], threshold=color_threshold):
         
                    for i, h in enumerate(hierarchy):
                        if h[3] == idx:
                            cv2.drawContours(temp_mask, contours, i, 0, cv2.FILLED)

                    kernel = np.ones((3, 3), np.uint8)
                    temp_mask = cv2.morphologyEx(temp_mask, cv2.MORPH_CLOSE, kernel)

                    final_alpha = (soft_mask * (temp_mask / 255.0) * 255).astype(np.uint8)
                    image_np = np.array(self.image.copy().convert("RGB"))
                    result_rgba = np.dstack((image_np, final_alpha))
                    return Image.fromarray(result_rgba, 'RGBA')

            print(f"No object met color match threshold of {color_threshold*100:.0f}% for color '{self.prompt['color']}'")

            image_to_save = self.image.copy()
            output_dir = os.path.join(os.path.dirname(__file__), 'wrong_images')
            os.makedirs(output_dir, exist_ok=True)
            image_to_save.save(os.path.join(output_dir, f"wrong_image_{self.imgID}.png"))
            self.image = self.generate_object()
         
            return self.remove_background_better() 

        fallback_alpha = (soft_mask * 255).astype(np.uint8)
        image_np = np.array(self.image.copy().convert("RGB"))
        result_rgba = np.dstack((image_np, fallback_alpha))
        return Image.fromarray(result_rgba, 'RGBA')


 

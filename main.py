from ml_warnings import *  # Suppress ML warnings first
from imports import *
from image import IMAGE_OBJECT
from dataset_creator import DATASET_CREATOR
from diffusers import FluxPipeline
from rembg import new_session
from diffusers import StableDiffusionInpaintPipeline
import torch
from PIL import Image
print("Loading Stable Diffusion pipeline...")
from transformers import AutoModelForImageSegmentation
torch.cuda.empty_cache()

pipe = FluxPipeline.from_pretrained(
    "black-forest-labs/FLUX.1-schnell",
    torch_dtype=torch.float16  
).to("cuda") 

pipeerke = StableDiffusionInpaintPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-inpainting",
    torch_dtype=torch.float16,
    revision="fp16", 
).to("cuda")

if torch.cuda.is_available():
    pipe = pipe.to("cuda")


print("Stable Diffusion pipeline loaded successfully!")

def create_asymmetric_sampler(n_bins=450, low=50, high=500, mean=150, std_left=60, std_right=150):
    """
    Create an asymmetric sampler function that returns sample_center function.
    Based on the distribution work from distribution.py but adapted for the smooth gamma distribution.
    
    Args:
        n_bins: Number of bins for the distribution
        low: Minimum center value
        high: Maximum center value
        mean: Target mean for num_boxes (not center)
        std_left: Left standard deviation (not used in gamma approach)
        std_right: Right standard deviation (not used in gamma approach)
    
    Returns:
        sample_center: Function that samples a center value
    """
    target_num_boxes = mean  
    target_center = 1024 / np.sqrt(target_num_boxes)  

    shape = 2.5 
    scale = 25  

    np.random.seed(42)  
    sample_size = 100000
    
    gamma_samples = np.random.gamma(shape, scale, sample_size) + 50  
    normal_samples = np.random.normal(target_center, 20, sample_size//2)
    combined_samples = np.concatenate([gamma_samples[:sample_size//2], normal_samples])
    combined_samples = np.clip(combined_samples, low, high)
    np.random.shuffle(combined_samples)
    sample_index = 0
    
    def sample_center(size=1):
        """Sample center value(s) from the pre-generated distribution"""
        nonlocal sample_index
        if size == 1:
        
            value = combined_samples[sample_index % len(combined_samples)]
            sample_index += 1
            return int(value)
        else:
            values = []
            for _ in range(size):
                values.append(int(combined_samples[sample_index % len(combined_samples)]))
                sample_index += 1
            return values
    
    return sample_center


prompts_small_test = [
    ("a rubber duck", "yellow", "toy"),
    ("a ceramic vase", "orange", "home decor"),
]
background_prompts = [
    "a tree on a field, nature",
]
session = new_session("u2net", device="cuda") 
print(type(session))

backgrounds = [
    # Plain & Minimalist
    "Pure white background",
    "Solid black background",
    "Light gray blank wall",
    "Soft beige neutral backdrop",
    "Pastel pink empty space",
    "Muted blue void",
    "Smooth concrete texture",
    "Plain paper texture",
    "Empty matte canvas",
    "Monochrome gradient (white to gray)",

    # Nature & Outdoor (Empty)
    "Clear blue sky (no clouds)",
    "Open green field (no objects)",
    "Smooth sandy desert",
    "Calm ocean horizon (empty)",
    "Misty mountain range (distant)",
    "Flat grassy plain",
    "Still lake reflection (no ripples)",
    "Snow-covered ground (untouched)",
    "Empty forest path (no people)",
    "Wheat field at sunset",

    # Sky & Weather
    "Overcast gray sky",
    "Golden sunrise (empty horizon)",
    "Deep twilight sky (no stars)",
    "Foggy blank atmosphere",
    "Soft rain mist (no objects)",
    "Hazy morning light",
    "Pure night sky (no moon/stars)",
    "Cloudless midday sky",
    "Sunset gradient (orange to purple)",
    "Moody storm clouds (no lightning)",

    # Textured & Abstract
    "Blurred bokeh lights",
    "Subtle linen texture",
    "Marble slab surface",
    "Wooden plank (grain only)",
    "Metallic brushed steel",
    "Smooth pebble texture",
    "Soft watercolor wash",
    "Geometric grid (faint lines)",
    "Minimal dot pattern",
    "Gritty asphalt ground",

    # Indoor & Architectural (Empty)
    "Empty white studio wall",
    "Clean hardwood floor",
    "Plain brick wall (neutral)",
    "Empty warehouse space",
    "Glass window (no view)",
    "Neutral carpet texture",
    "Plain stucco wall",
    "Empty elevator interior",
    "Blank theater stage",
    "Smooth tile floor",

    # Futuristic & Digital
    "Cyberpunk neon grid",
    "Glowing blue datastream",
    "Holographic light haze",
    "Digital pixel noise",
    "Tron-like grid floor",
    "Empty VR void",
    "Sci-fi energy glow",
    "Minimal UI backdrop",
    "Futuristic white lab",
    "LED light trail (abstract)",

    # Artistic & Painted
    "Vanilla cream canvas",
    "Oil paint smudge (subtle)",
    "Ink wash paper",
    "Abstract watercolor blot",
    "Chalkboard (blank)",
    "Pastel gradient fade",
    "Impressionist blur",
    "Charcoal sketch texture",
    "Empty gallery wall",
    "Washed acrylic strokes",

    # Urban & Man-Made (Empty)
    "Empty parking lot",
    "Clean subway tunnel",
    "Abandoned road (no cars)",
    "Rooftop view (no people)",
    "Empty train station",
    "Neon alleyway (no trash)",
    "Highway overpass (no traffic)",
    "Empty airport terminal",
    "Bridge underpass (clean)",
    "Empty warehouse ceiling",

    # Fantasy & Dreamlike
    "Floating island (empty)",
    "Mystical fog valley",
    "Celestial void (no stars)",
    "Enchanted glowing mist",
    "Surreal floating rocks",
    "Dreamy pastel clouds",
    "Empty crystal cave",
    "Ethereal light portal",
    "Soft glowing orb (alone)",
    "Magical rune circle (faint)",

    # Seasonal & Time-Based
    "Autumn leaves (ground only)",
    "Winter frost (no trees)",
    "Spring blossom petals (floating)",
    "Summer heat haze",
    "Empty beach at dawn",
    "Meadow with morning dew",
    "Frozen lake (no cracks)",
    "Dry desert canyon (no life)",
    "Raindrops on window (no view)",
    "Empty vineyard rows"
]

prompts = [
    ("a ripe apple", "red", "fruit"),
    ("a tennis ball", "green", "sport"),
    ("a rubber duck", "yellow", "toy"),
    ("a ceramic vase", "orange", "home decor"),
    ("a leather wallet", "brown", "accessory"),
    ("a traffic cone", "orange", "safety"),
    ("a bar of soap", "red", "hygiene"),
    ("a fork", "silver", "tool"),
    ("a pong ball", "blue", "sport"),
    ("a rubber ball", "blue", "sport"),
    ("a whiteboard marker", "black", "stationery"),
    ("a carrot", "orange", "vegetable"),
    ("a fire hydrant", "red", "safety"),
    ("a rose", "red", "flower"),
    ("a highlighter", "yellow", "stationery"),
    ("a candle", "white", "home decor"),
     ("a crow", "black", "bird"),
    ("a tire", "black", "vehicle part"),
    ("a banana", "yellow", "fruit"),
     ("a crow feather", "black", "nature"),
    ("a rubber glove", "yellow", "tool"),
    ("a golf hat", "white", "sport"),
    ("a chess king", "black", "chess piece"),
]

colors = [
    ["red", "green"],                 # apple (different ripeness)
    ["green"],               # tennis ball (neon, classic)
    ["yellow", "red"],              # rubber duck (common variants)
    ["blue", "green"],                 # ceramic vase (common colors)
    ["brown", "black"],                  # leather wallet (natural tones)

    ["orange", "yellow", "pink"],               # traffic cone (safety colors)
    ["blue", "green"],                 # bar of soap (common variants)
    ["silver", "gold"],            # a fork (metallic options)
    ["orange", "blue", "blue"],              # ping pong ball (bright colors)
    
    ["black", "blue"], #rubber ball
    ["yellow", "black"], # whiteboard marker
    ["orange"], # carrot
    ["red"], # fire hydrant
    ["red", "black"], #rose
    ["yellow", "green"], # highlighter
    ["white", "yellow"], #candle
    ["black"], # crow
    ["black", "white"], # tire
    ["yellow", "all black"], # banana
    ["black"], # crow feather
    ["yellow", "green"], # rubber glove
    ["white", "black"], # golf hat
    ["black", "white"], # chess king

   ["red", "green", "yellow"],               # sunflower (petal shades)
    ["red", "brown", "gray"],                   # brick (weathering colors)

]
promt_parts_many_list = []
prompt_parts_entry =  {
        'start': "One clear example of a",
        'end': "on a white background, centered and well-lit. No other elements present. Only one object in the image. A single object. A single object only."
    }
for i in range(20):
    promt_parts_many_list.append(prompt_parts_entry)
promt_test = [
    ("teddy bear", "red", "toy"),
    ("coffee mug", "ceramic", "kitchen"),
    ("fork", "silver", "cutlery"),
    ("a candle", "white", "home decor"),
    ("a crow", "black", "bird"),
    ("a tire", "black", "vehicle part"),
    ("a banana", "yellow", "fruit"),
    ("a cactus", "green", "plant"),
    ("a seahorse", "brown", "marine animal"),
    ]
colors__tester = [
  
    ["black","brown"], #teddy
    ["yellow", "blue"], #coffee mug
    ["golden"], #fork
    ["white", "yellow"], #candle
    ["black"], #crow
    ["black"], #tire
    ["all black", "yellow"], #banana
     ["green"], #cactus,
     ["brown"],
     ["red", "yellow", "pink"]
]


prompt_parts = {'start': "High quality photo of a single, only one" , 'end': "centered in the middle of the image on the white background, studio background. A single object."}
negative_prompt = "multiple objects, cut off, cropped, close up, out of frame, sketch, painting, reflection, shadow, text, watermark"


asymmetric_sampler = create_asymmetric_sampler(n_bins=450, low=80, high=500, mean=150, std_left=60, std_right=150)

model = AutoModelForImageSegmentation.from_pretrained("briaai/RMBG-1.4",trust_remote_code=True)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model.to(device)
def load_categories_from_json(json_file_path):
    """
    Load categories from JSON file and create prompts and colors lists
    similar to prompts__test and colors__test format
    """
    import json
    
    with open(json_file_path, 'r') as f:
        data = json.load(f)
    
    prompts_from_json = []
    colors_from_json = []
    
    for item in data['image_objects']:
        category = item['categorie']
        colors = item['colors']
        super_category = item['super_category']
        first_color = colors[0] if colors else "default"
        
        prompt_tuple = (category, first_color, super_category)
        prompts_from_json.append(prompt_tuple)
        
        colors_from_json.append(colors)
    prompts_from_json.reverse()
    colors_from_json.reverse()
    return prompts_from_json, colors_from_json


prompts_from_categories, colors_from_categories = load_categories_from_json('singular_categories.json')
print(f"Loaded {len(prompts_from_categories)} categories from JSON.")
print("Sample prompts:", prompts_from_categories[:5])
print("Sample colors:", colors_from_categories[:5])
#def __init__(self, pipe,session, image_to_image_pipe, prompts,prompt_parts, background_prompts,visibility, num_boxes, distribution, max_overlap_percent, pos_neg_ratio, model_background=None):
dataset = DATASET_CREATOR(pipe,session, pipeerke,prompts_from_categories[:6],prompt_parts,backgrounds,75,20,asymmetric_sampler,80,0.5, model_background=model)
dataset.generate_dataset(promt_parts_many_list, 15,colors_from_categories) 
annotations = dataset.save_as_coco("./newer")

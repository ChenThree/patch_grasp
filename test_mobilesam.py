import torch
from time import time
from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor

model_type = "vit_t"
sam_checkpoint = "./weights/mobile_sam.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

mobile_sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
mobile_sam.to(device=device)
mobile_sam.eval()

predictor = SamPredictor(mobile_sam)

params = sum(p.numel() for p in predictor.model.parameters())
print(f'paras == {params}')
params = sum(p.numel() for p in predictor.model.image_encoder.parameters())
print(f'image encoder paras == {params}')

images = torch.randn((1, 3, 1024, 1024), dtype=torch.float32, device='cuda')
predictor.set_torch_image(images, original_image_size=(1024, 1024))
feats = predictor.features
print(feats.shape)

start = time()
T = 100
for i in range(T):
    torch.cuda.synchronize()
    images = torch.randn((1, 3, 1024, 1024), dtype=torch.float32, device='cuda')
    predictor.set_torch_image(images, original_image_size=(1024, 1024))
    feats = predictor.features
print((time() - start) * 1e3 / T)
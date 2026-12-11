import cv2 
import numpy as np
from helper import show_image

bill_img = cv2.imread(r"/home/skm/Downloads/DAR/test_images/image copy 2.png")
ad_img = cv2.imread(r"/home/skm/Downloads/DAR/test_images/test2.png")

billboard_mask = np.zeros(bill_img.shape[:2], dtype=np.uint8)

def click_event(event, x, y, flags, params):
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Clicked point: ({x}, {y})")

points = np.array([
    [511, 95],
    [588, 86],
    [596, 217],
    [515, 223]
], dtype=np.int32)

cv2.fillPoly(billboard_mask, [points], 255)

def create_region(mask, kernel_size, bill_img):
    kernel = np.ones(kernel_size, np.uint8)
    expanded_mask = cv2.dilate(mask, kernel, iterations=1)

    # show_image(expanded_mask)

    ring_mask = cv2.subtract(
        expanded_mask,
        mask
    )

    environment = cv2.bitwise_and(
        bill_img,
        bill_img,
        mask=ring_mask
    )
    show_image(environment)
    show_image(ring_mask)

    return environment, ring_mask

local_region, local_mask = create_region(billboard_mask, (51,51), bill_img)
wide_region, wide_mask = create_region(billboard_mask, (1000, 1000), bill_img)

def get_lighting_stats(image, mask):

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    # show_image(lab)

    L = lab[:, :, 0][mask > 0].astype(np.float32)
    a = lab[:, :, 1][mask > 0].astype(np.float32)
    b = lab[:, :, 2][mask > 0].astype(np.float32)

    return {
            "L_mean": float(np.mean(L)),
            "L_median": float(np.median(L)),
            "L_std": float(np.std(L)),
            "L_p10": float(np.percentile(L, 10)),
            "L_p90": float(np.percentile(L, 90)),
            "a_mean": float(np.mean(a)),
            "b_mean": float(np.mean(b)),
        }

local_values = get_lighting_stats(bill_img, billboard_mask)
wide_values = get_lighting_stats(bill_img, wide_mask)

def ad_color(ad_img, env_median):
    ad_lab = cv2.cvtColor(ad_img, cv2.COLOR_BGR2LAB).astype(np.float32)

    aL = ad_lab[:, :, 0]
    a_median_l = np.median(aL)

    if a_median_l == 0:
        return ad_img

    scale = env_median / aL

    scale = np.clip(scale, 0.7, 1.3)

    ad_lab[:, :, 0] = np.clip(aL * scale, 0, 255)

    return cv2.cvtColor(ad_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

ad_lit = ad_color(ad_img, local_values['L_mean'])
show_image(ad_lit)


# result = bill_img.copy()
# result[billboard_mask > 0] = warped_ad[billboard_mask > 0]
# show_image(result)

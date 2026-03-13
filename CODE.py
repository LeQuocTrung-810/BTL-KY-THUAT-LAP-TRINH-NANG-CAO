import cv2
import numpy as np
import time

def resize_image(image, new_width, new_height):
    h, w = image.shape
    resized = np.zeros((new_height, new_width), dtype=np.uint8)

    x_ratio = w / new_width
    y_ratio = h / new_height

    for i in range(new_height):
        for j in range(new_width):
            px = int(j * x_ratio)
            py = int(i * y_ratio)
            resized[i, j] = image[py, px]

    return resized

def mean_filter(block):
    h, w = block.shape
    result = block.copy()

    for i in range(1, h - 1):
        for j in range(1, w - 1):
            s = 0
            for x in range(-1, 2):
                for y in range(-1, 2):
                    s += block[i + x, j + y]
            result[i, j] = s // 9

    return result

def divide_and_conquer(image, block_size):
    h, w = image.shape
    output = np.zeros((h, w), dtype=np.uint8)

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):

            block = image[i:i+block_size, j:j+block_size]

            if block.shape[0] < block_size or block.shape[1] < block_size:

                padded = np.zeros((block_size, block_size), dtype=np.uint8)
                padded[:block.shape[0], :block.shape[1]] = block

                filtered = mean_filter(padded)

                output[i:i+block.shape[0], j:j+block.shape[1]] = \
                    filtered[:block.shape[0], :block.shape[1]]

            else:
                filtered = mean_filter(block)
                output[i:i+block_size, j:j+block_size] = filtered

    return output

original_color = cv2.imread("test.jpg")

if original_color is None:
    print("Khong doc duoc anh!")
    exit()

original_gray = cv2.cvtColor(original_color, cv2.COLOR_BGR2GRAY)

resized_gray = resize_image(original_gray, 1024, 1024)

block_size = 64

start = time.time()

result_img = divide_and_conquer(resized_gray, block_size)

end = time.time()

print("Processing time:", end - start)

cv2.imshow("Original Color Image", original_color)
cv2.imshow("Original Gray Image", original_gray)
cv2.imshow("Resized Gray Image", resized_gray)
cv2.imshow("Result - Divide and Conquer", result_img)

cv2.waitKey(0)
cv2.destroyAllWindows()
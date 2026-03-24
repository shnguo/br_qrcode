import cv2

# 1. Initialize the WeChat QR Code detector with the 4 pre-trained AI models
detector = cv2.wechat_qrcode_WeChatQRCode(
    "models/detect.prototxt", "models/detect.caffemodel", 
    "models/sr.prototxt", "models/sr.caffemodel"
)

# 2. Load your image
img = cv2.imread("dynamic_sm4_qr.png")

# 3. Detect AND Decode in one line of code
decoded_text, bounding_boxes = detector.detectAndDecode(img)

# Print the results
for text in decoded_text:
    print("QR Code says:", text)
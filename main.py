from ultralytics import YOLO
import cv2 
import cvzone
import math
from sort import *
cap = cv2.VideoCapture("videos/car.mp4")   #you may use video file also here instead of 0 -> not need to cap.set()

model = YOLO("yolo-Weights/yolov8n.pt")
classNames = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
              "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
              "elephant","bear","zebra","giraffe","backpack","umbrella  ","handbag","tie","suitcase","frisbee",
              "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket", "bottle",
              "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake",
              "chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
              "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
mask = cv2.imread("mask.png")
while True:
    sucess, img = cap.read()
    imgRegion = cv2.bitwise_and(img, mask)
    results = model(imgRegion, stream=True)
    for r in results:
        boxes = r.boxes
        for box in boxes:

            #bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            #cv2.rectangle(img, (x1, y1), (x2, y2), (255,0,255), 3)

            w , h = x2 - x1, y2 - y1
            x1, y1, w, h = int(x1), int(y1), int(w), int(h)
            cvzone.cornerRect(img, (x1, y1, w, h))

            #confidence
            conf = math.ceil((box.conf[0]*100))/100
            #class name
            cls = int(box.cls[0])
            current_class = classNames[cls]

            if current_class == "car" or current_class == "truck" or current_class == "bus" or current_class == "motorcycle" and conf > 0.3:
                cvzone.putTextRect(img, f'{current_class} {conf}', (max(0,x1), max(35,y1)), scale=1.5, thickness=2, offset=3)
                cvzone.cornerRect(img, (x1, y1, w, h),l=9)     #l=9 means the bounding box will have stylish corners of 9px length.
                #offset- controls the **padding (gap)** between the text and the surrounding rectangle background
    
    cv2.imshow("Image Region", imgRegion)
    cv2.waitKey(1)
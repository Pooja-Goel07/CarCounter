from ultralytics import YOLO
import cv2 
import cvzone
import math
from sort import *
cap = cv2.VideoCapture("videos/car.mp4")  

model = YOLO("yolo-Weights/yolov8n.pt")
classNames = ["person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light",
              "fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow",
              "elephant","bear","zebra","giraffe","backpack","umbrella  ","handbag","tie","suitcase","frisbee",
              "skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket", "bottle",
              "wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog",
              "pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote",
              "keyboard","cell phone","microwave","oven","toaster","sink","refrigerator",
              "book","clock","vase","scissors","teddy bear","hair drier","toothbrush"]
mask = cv2.imread("mask.png")

#tracker
tracker = Sort(max_age = 20, min_hits = 3, iou_threshold=0.3)
totalCoount = [] #to store unique IDs
limits = [385, 370, 1053, 370]  #x1,y1,x2,y2

while True:
    sucess, img = cap.read()
    imgRegion = cv2.bitwise_and(img, mask)

    imgGraphics = cv2.imread("counter.png", cv2.IMREAD_UNCHANGED)
    img = cvzone.overlayPNG(img, imgGraphics, (-50,-160))

    results = model(imgRegion, stream=True)

    detections=np.empty((0, 5))
    for r in results:
        boxes = r.boxes
        for box in boxes:

            #bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            #cv2.rectangle(img, (x1, y1), (x2, y2), (255,0,255), 3)

            w , h = x2 - x1, y2 - y1
            x1, y1, w, h = int(x1), int(y1), int(w), int(h)

            #confidence
            conf = math.ceil((box.conf[0]*100))/100
            #class name
            cls = int(box.cls[0])
            current_class = classNames[cls]

            if (current_class in ["car", "truck", "bus"] and conf > 0.3):

                # cvzone.putTextRect(img, f'{current_class} {conf}', (max(0,x1), max(35,y1)), scale=1.5, thickness=2, offset=3) # only keep id numbers
                # cvzone.cornerRect(img, (x1, y1, w, h), l=9)
                #offset- controls the **padding (gap)** between the text and the surrounding rectangle background
                currentArray=np.array([x1, y1, x2, y2, conf])
                detections=np.vstack((detections, currentArray))
                
    resultsTracker = tracker.update(detections)
    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 0, 255), 5)
    for result in resultsTracker:
        x1, y1, x2, y2, id = map(int, result)
        w, h = x2 - x1, y2 - y1

        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
        cvzone.putTextRect(
            img,
            f"{id}",
            (max(0, x1), max(75, y1)),
            scale=1.5,
            thickness=2,
            offset=3
        )
        cx,cy = x1 + w // 2, y1 + h // 2
        cv2.circle(img, (cx, cy), 2, (255, 0, 255), cv2.FILLED)

        if limits[0] < cx < limits[2] and limits[1] - 15 < cy < limits[3] + 15:
            if totalCoount.count(id) == 0:
                totalCoount.append(id)
                cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 5) # change line color when counted
                # totalCoount += 1 #but same id can be counted multiple times
            
    #cvzone.putTextRect(img, f'Count: {len(totalCoount)}', (50, 50), scale=2, thickness=3, offset=10)
    cv2.putText(img, str(len(totalCoount)), (250, 95), cv2.FONT_HERSHEY_PLAIN, 4, (50, 50, 255), 8)

    # cv2.imshow("Image Region", imgRegion)
    cv2.imshow("Image", img)
    cv2.waitKey(0)
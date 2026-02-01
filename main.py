import handtrack as htm
import cv2 as cv
import numpy as np
import os
import time

folder_path="/home/edward/programing/python/anaconda/jupyter/Draw_project/headers"
mylist=os.listdir(folder_path)

overlaylist=[]
brushthickness=15
eraserthickness=80
for impath in mylist:
    image=cv.imread(f'{folder_path}/{impath}')
    overlaylist.append(image)
print(len(overlaylist))
header=overlaylist[0]
header = cv.resize(header, (1280, 125)) 
drawcolor=(255,0,255)
cap=cv.VideoCapture(0)

cap.set(3,1280)
cap.set(4,720)

detctor=htm.handdetector(detectioncon=0.85)
xp,yp=0,0
imgcanvas=np.zeros((720,1280,3),np.uint8)
while True:
    success,img=cap.read()
    img=cv.flip(img,1)


    #find hand landmarks
    img=detctor.findhands(img)
    lmlist=detctor.findposition(img,draw=False)
    if len(lmlist)!=0:
        #print(lmlist)

        x1,y1= lmlist[8][1:]  #index finger tip
        x2,y2= lmlist[12][1:] #middle finger tip

        #check which fingers are up

        fingers=detctor.fingersup()
        print(fingers)

        #if selection mode - two fingers are up
        if fingers[1] and fingers[2]:
            xp,yp=0,0
            print("selection mode")
            #checking for the click
            if y1<125:
                if 250<x1<425:
                    header=overlaylist[0]
                    header = cv.resize(header, (1280, 125))
                    drawcolor=(255,0,255) 
                elif 550<x1<725:
                    header=overlaylist[1]
                    header = cv.resize(header, (1280, 125))
                    drawcolor=(255,0,0)
                elif 800<x1<950:
                    header=overlaylist[3]
                    header = cv.resize(header, (1280, 125))
                    drawcolor=(0,255,0) 
                elif 1050<x1<1200:
                    header=overlaylist[2]
                    header = cv.resize(header, (1280, 125))
                    drawcolor=(0,0,0) 
            cv.circle(img,(x1,y1),25,drawcolor,cv.FILLED)


        #if we have the drawing mode - index finger is up
        if fingers[1] and fingers[2]==False:
               print("drawing mode")
               cv.circle(img,(x1,y1),15,drawcolor,cv.FILLED)
               if xp==0 and yp==0:
                   xp,yp=x1,y1
               cv.line(img,(xp,yp),(x1,y1),drawcolor,brushthickness)
               cv.line(imgcanvas,(xp,yp),(x1,y1),drawcolor,brushthickness)
            
               if drawcolor==(0,0,0):
                   cv.line(img,(xp,yp),(x1,y1),drawcolor,eraserthickness)
                   cv.line(imgcanvas,(xp,yp),(x1,y1),drawcolor,eraserthickness)
               else:
                   cv.line(img,(xp,yp),(x1,y1),drawcolor,brushthickness)
                   cv.line(imgcanvas,(xp,yp),(x1,y1),drawcolor,brushthickness)
               xp,yp=x1,y1



    #setting the header image 
    img[0:125,0:1280]=header


    img=cv.addWeighted(img,0.8,imgcanvas,0.5,0)
    cv.imshow("Image",img)

    cv.waitKey(1)
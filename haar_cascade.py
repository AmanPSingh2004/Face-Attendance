import cv2
import os

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_alt.xml"
)

# file='database_photos'
#
# img = cv2.imread(os.path.join(file,"Ratan_Tata.jpeg"))

img = cv2.imread('23_batch1.jpeg')

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

img = cv2.resize(img, (800, 600))


cv2.imshow("Faces", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

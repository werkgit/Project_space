import cv2

img = cv2.imread("/home/ux640/live-visual-search/data/taxi_dataset/dataset/taxis/000001.jpg")
cv2.imshow("Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()

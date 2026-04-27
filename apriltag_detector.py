import pyrealsense2 as rs
import numpy as np
import cv2
from pupil_apriltags import Detector
import math

def rotation_to_euler(R):
	sy=math.sqrt(R[0,0]*R[0,0]+R[1,0]*R[1,0])
	singular=sy<1e-6
	if not singular:
		roll=math.atan2(R[2,1],R[2,2])
		pitch=math.atan2(-R[2,0],sy)
		yaw=math.atan2(R[1,0],R[0,0])

	else:
		roll=math.atan2(-R[1,2],R[1,1])
		pitch=math.atan2(-R[2,0],sy)
		yaw=0

	return roll,pitch,yaw

pipeline = rs.pipeline()
config=rs.config()
config.enable_stream(rs.stream.color,640,480,rs.format.bgr8,15)
profile=pipeline.start(config)

intrinsics=profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()

fx=intrinsics.fx
fy=intrinsics.fy
cx=intrinsics.ppx
cy=intrinsics.ppy

print("Camera intrinsics:", fx,fy,cx,cy)

tagsize=0.0254 #when we decide on print size of our tags CHANGE THIS its in meters btw

detector=Detector(families="tag36h11")
print("running")

while True:
	frames=pipeline.wait_for_frames()
	frame=frames.get_color_frame()
	if not frame:
		continue
	image=np.asanyarray(frame.get_data())
	gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
	tags=detector.detect(gray,estimate_tag_pose=True,camera_params=[fx,fy,cx,cy],tag_size=tagsize)
	h,w,_=image.shape
	frame_center=(w//2,h//2)
	cv2.circle(image,frame_center,5,(255,255,0),-1)
	for tag in tags:
		corners=tag.corners.astype(int)
		for i in range(4):
			cv2.line(image, tuple(corners[i]),tuple(corners[(i+1)%4]),(0,255,0),2)
		center=tuple(tag.center.astype(int))
		cv2.circle(image,center,5,(0,0,255),-1)
		x_offset=center[0]-frame_center[0]
		y_offset=center[1]-frame_center[1]
		cv2.putText(image,f"ID:{tag.tag_id}",(center[0],center[1]-30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(255,0,0),2)
		cv2.putText(image,f"px:({x_offset},{y_offset})",(center[0],center[1]+20),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
		if tag.pose_t is not None:
			x,y,z=tag.pose_t.flatten()
			cv2.putText(image,f"X:{x:.2f}m",(10,30),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
			cv2.putText(image,f"Y:{y:.2f}m",(10,60),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
			cv2.putText(image,f"Z:{z:.2f}m",(10,90),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
		if tag.pose_R is not None:
			r,p,y=rotation_to_euler(tag.pose_R)
			r_deg=math.degrees(r)
			p_deg=math.degrees(p)
			y_deg=math.degrees(y)
			cv2.putText(image,f"Roll:{r_deg:.1f}m",(10,120),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
			cv2.putText(image,f"Pitch:{p_deg:.1f}m",(10,150),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
			cv2.putText(image,f"Yaw:{y_deg:.1f}m",(10,180),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,0),2)
	cv2.imshow("AprilTags Pose",image)
	if cv2.waitKey(1) & 0xFF == 27:
		break
pipeline.stop()
cv2.destroyAllWindows()

#!/usr/bin/env python3

# Author: Connor McGuile
# Latest author: Adarsh Jagan Sathyamoorthy
# Feel free to use in any way.

# A custom Dynamic Window Approach implementation for use with Turtlebot.
# Obstacles are registered by a front-mounted laser and stored in a set.
# If, for testing purposes or otherwise, you do not want the laser to be used,
# disable the laserscan subscriber and create your own obstacle set in main(),
# before beginning the loop. If you do not want obstacles, create an empty set.
# Implentation based off Fox et al.'s paper, The Dynamic Window Approach to
# Collision Avoidance (1997).

# VERSION NOTES 
# This version detects regions of transparent obstacles and linearly extrapolates them.
# It uses a costmap for detecting obstacles instead of raw scans. 
# NOTE: Obstacle costs for the trajectories are calculated based on distance to obstacle grids in the costmap and not by
# checking if the trajectory lies on the obstacle. The latter is inefficient and could lead to collisions in some cases. 

# TODO: Add subscriber callback function for reference image from VLM (GPT-4v).
# TODO: Integrate function that can handle vegetation using MIMs (Multi-layer Intensity Maps).
# TODO: Make the code robot independent. 

import rclpy
import math
import numpy as np
from numpy.lib.stride_tricks import as_strided
from std_msgs.msg import Float32, Float32MultiArray
from cv_bridge import CvBridge, CvBridgeError

from geometry_msgs.msg import Twist, PoseArray, PointStamped
from nav_msgs.msg import OccupancyGrid, Odometry
import sensor_msgs.msg
from sensor_msgs.msg import LaserScan, CompressedImage
import time
import sys
import csv

# Headers for local costmap subscriber
from matplotlib import pyplot as plt
from matplotlib.path import Path
from PIL import Image

import sys
import copy
# OpenCV
import cv2

def euler_from_quaternion(x, y, z, w):
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = math.atan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = +1.0 if t2 > +1.0 else t2
    t2 = -1.0 if t2 < -1.0 else t2
    pitch_y = math.asin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = math.atan2(t3, t4)

    return roll_x, pitch_y, yaw_z

class Config():
    # simulation parameters

    def __init__(self, node):
        
        # Robot parameters
        self.max_speed = 0.25 #0.6     # [m/s]
        self.min_speed = 0.0     # [m/s]
        self.max_yawrate = 0.4   # [rad/s]
        self.max_accel = 1       # [m/ss]
        self.max_dyawrate = 3.2  # [rad/ss]
        
        self.v_reso = 0.10 #0.30              # [m/s]
        self.yawrate_reso = 0.2  # [rad/s]
        
        self.dt = 0.5  # [s]
        self.predict_time = 2.0 #3.5 #2.0 #1.5  # [s]
        
        # 1===
        self.to_goal_cost_gain = 10.0         # lower = detour
        self.obs_cost_gain = 10.0          # Used with costmap
        self.speed_cost_gain = 0.1   # 0.1   # lower = faster
        self.ref_path_cost_gain = 7.5          # Used relative to robot
        # self.obs_cost_gain = 3.2           # lower z= fearless (used with scan)
        
        self.robot_radius = 0.65  # [m]
        self.x = 0.0
        self.y = 0.0
        self.v_x = 0.0
        self.v_y = 0.0
        self.w_z = 0.0
        self.goalX = 0.0006
        self.goalY = 0.0006
        self.th = 0.0

        self.x_odom_prev = 0.0
        self.y_odom_prev = 0.0
        self.theta_prev = 0.0
        self.x_odom_curr = 0.0
        self.y_odom_curr = 0.0
        self.theta_curr = 0.0

        self.collision_threshold = 0.3 # [m]

        # confidence = input("Enter Confidence Threshold : ")
        # self.conf_thresh = float(confidence)
        self.conf_thresh = 0.80

        # DWA output
        self.min_u = []

        self.stuck_status = False
        self.stuck_count = 0
        self.pursuing_safe_loc = False
        self.okay_locations = []
        self.stuck_locations = []


        # Costmap
        self.scale_percent = 300 # percent of original size
        self.costmap_shape = (200, 200)
        self.costmap_resolution = 0.05
        print("MIM Started!")
        # self.costmap_baselink_high = np.zeros(self.costmap_shape, dtype=np.uint8)
        # self.costmap_baselink_mid = np.zeros(self.costmap_shape, dtype=np.uint8)
        # self.costmap_baselink_low = np.zeros(self.costmap_shape, dtype=np.uint8)
        
        self.intensitymap_low = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.intensitymap_mid = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.intensitymap_high = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.intensitymap_low_inflated = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.intensitymap_mid_inflated = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.intensitymap_diff_inflated = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.glass_costmap = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.glass_costmap_inflated = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.planning_costmap = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.viz_costmap = cv2.cvtColor(self.glass_costmap, cv2.COLOR_GRAY2RGB)
        self.viz_costmap_inflated = cv2.cvtColor(self.glass_costmap_inflated, cv2.COLOR_GRAY2RGB)
        self.obs_low_mid_high = np.argwhere(self.intensitymap_low > 150) # should be null set
        self.kernel_size = (9, 9) # for glass #(11, 11) for everything else
        
        self.roi_shape = (100, 100)
        self.roi_prev = np.zeros(self.roi_shape, dtype=np.uint8)
        self.roi_curr = np.zeros(self.roi_shape, dtype=np.uint8)
        self.roi_combined = np.zeros(self.roi_shape, dtype=np.uint8)
        self.diff_curr = np.zeros(self.costmap_shape, dtype=np.uint8)
        self.flag = 0
        self.counter = 0

        self.obs_consideration_thresh = 100
        
        

        # For cost map clearing
        self.height_thresh = 75 #150
        self.intensity_thresh = 180
        self.alpha = 0.35
        
        # For on-field visualization
        self.viz_pub = node.create_publisher(sensor_msgs.msg.Image, "/viz_costmap", 10)
        self.br = CvBridge()

        # Glass shadow isolation 
        self.glass_intensity_upper_th = 150 # threhold intensties that reflect the range of the glass shadow in the mid map
        self.glass_intensity_lower_th = 90
        self.noise_removal_threshold = 15 #20 #2 # blob size threshold to remove small noise patches
        self.intmap_mid_binary_thresh = 10 #threshold to convert grascale imid intensity map to a binary image
        # self.glass_shadow_cleaned = np.zeros_like(self.roi_curr)
        self.clearing_time = 25 #50

        # Linear Extrapolation
        self.line_length = 20
        self.line_thickness = 1

        # Map inflation
        self.uniform_inflation_kernel = np.ones(self.kernel_size, np.uint8)

        # VLM Reference path
        self.ref_path = []
        self.x_ref_odom = []
        self.y_ref_odom = []
        self.waypoint_curr = None
        self.x_ref_max = 0.0
        self.y_ref_avg = 0.0

        # Goal direction condition
        self.goal_dir_max = 75 # degrees
        self.wp_dir_max = 60

        self.head_to_goal_thresh = 2



    # Callback for Odometry
    def assignOdomCoords(self, msg):
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        rot_q = msg.pose.pose.orientation
        (roll,pitch,theta) = euler_from_quaternion ([rot_q.x,rot_q.y,rot_q.z,rot_q.w])
        # (roll,pitch,theta) = euler_from_quaternion ([rot_q.z, -rot_q.x, -rot_q.y, rot_q.w]) # used when lego-loam is used
        
        self.th = theta
        # print("Theta of body wrt odom:", self.th/0.0174533)

        # Get robot's current velocities
        self.v_x = msg.twist.twist.linear.x
        self.v_y = msg.twist.twist.linear.y
        self.w_z = msg.twist.twist.angular.z 
        # print("Robot's current velocities", [self.v_x, self.w_z])



    # Callback for goal from POZYX
    def target_callback(self, data):
        print("---------------Inside Final Goal Callback------------------------")

        # print("Obtaining goal (r, theta) wrt ROBOT")
        # radius = data.linear.x # this will be r
        # theta = data.linear.y * 0.0174533 # this will be theta
        # print("r and theta:",data.linear.x, data.linear.y)
        
        # # Goal wrt robot frame        
        # goalX_rob = radius * math.cos(theta)
        # goalY_rob = radius * math.sin(theta)

        # # Goal wrt odom frame (from where robot started)
        # self.goalX =  self.x + goalX_rob*math.cos(self.th) - goalY_rob*math.sin(self.th)
        # self.goalY = self.y + goalX_rob*math.sin(self.th) + goalY_rob*math.cos(self.th)
        
        # print("Self odom:",self.x, self.y)
        # print("Goals wrt odom frame:", self.goalX, self.goalY)

        # If goal is published as x, y coordinates wrt odom uncomment this
        # print("Obtaining goal wrt ODOM")
        self.goalX = data.linear.x
        self.goalY = data.linear.y

    
    def ref_path_callback(self, data):
        self.ref_path = []
        self.x_ref_odom = []
        self.y_ref_odom = []
        # print("Length of reference path", len(data.poses))
        if len(data.poses) >0:
            for i in range(len(data.poses)):
                print("Reference waypoint ", i, " : ", data.poses[i].position.x, data.poses[i].position.y)
                self.ref_path.append((data.poses[i].position.x, data.poses[i].position.y))
                self.x_ref_odom.append(data.poses[i].position.x)
                self.y_ref_odom.append(data.poses[i].position.y)


            # If using reference path following without averaging between y-axis points wrt robot
            self.waypoint_curr = self.ref_path[len(data.poses)-1] # Choose the closest point as first waypoint
        
        else:
            self.ref_path = []
            self.x_ref_odom = []
            self.y_ref_odom = []
            self.waypoint_curr = None





    def intensity_map_low_cb(self, data_low):

        # Obtain lower intensity map
        # data_low = rospy.wait_for_message('intensity_map_low', OccupancyGrid)
        int_low = np.reshape(data_low.data, (int(math.sqrt(len(data_low.data))), -1))
        int_low = np.rot90(np.fliplr(int_low), 1, (1, 0)) +128 #Added +128 to shift the range from [-128,128] to [0,256]

        im_low_image = Image.fromarray(np.uint8(int_low))
        self.intensitymap_low = np.array(im_low_image.rotate(-0))
        self.intensitymap_low = np.rot90(np.uint8(self.intensitymap_low),2)

        # Inflation
        # dilated_low = cv2.dilate(self.intensitymap_low, self.uniform_inflation_kernel, iterations =1)
        # self.intensitymap_low_inflated = np.array(dilated_low)
        # self.intensity_low_pub.publish(self.br.cv2_to_imgmsg(self.intensitymap_low_inflated, encoding="mono8"))


    def intensity_map_high_cb(self, data_high):

        # Obtain higher intensity map
        int_high = np.reshape(data_high.data, (int(math.sqrt(len(data_high.data))), -1))
        int_high = np.rot90(np.fliplr(int_high), 1, (1, 0)) +128 #Added +128 to shift the range from [-128,128] to [0,256]

        im_high_image = Image.fromarray(np.uint8(int_high))
        self.intensitymap_high = np.array(im_high_image.rotate(-0))
        self.intensitymap_high = np.rot90(np.uint8(self.intensitymap_high),2)

        # Inflation
        # dilated_high = cv2.dilate(self.intensitymap_high, self.uniform_inflation_kernel, iterations =1)
        # self.intensitymap_high_inflated = np.array(dilated_high)
        # self.intensity_high_pub.publish(self.br.cv2_to_imgmsg(self.intensitymap_high_inflated, encoding="mono8"))



    #Callback for MID intensity map
    def intensity_map_mid_cb(self, data):
        # print("Inside Mid intensity Map Callback!")

        # Mid Intensity Map
        int_mid = np.reshape(data.data, (int(math.sqrt(len(data.data))), -1))
        int_mid = np.rot90(np.fliplr(int_mid), 1, (1, 0)) +128 #Added +128 to shift the range from [-128,128] to [0,256]

        # int_mid[np.where(int_mid==-128)]=0

        # print("min max of int mid callback :",np.min(int_mid),np.max(int_mid))

        im_mid_image = Image.fromarray(np.uint8(int_mid))
        self.intensitymap_mid = np.array(im_mid_image.rotate(-0))
        self.intensitymap_mid = np.rot90(np.uint8(self.intensitymap_mid),2) # Rotating by 180 deg

        # Inflation
        kernel1 = self.uniform_inflation_kernel
        # kernel2 = np.tril(kernel1, 3) # Bottom left triangle will be 1s
        # kernel2 = np.triu(kernel2, -3) # Top right triangle will be 1s
        # kernel1[:, 6:11] = 0 # inflates vertically
        #kernel = np.transpose(kernel2)
        #kernel = np.rot90(kernel2)

        kernel = kernel1
        #print(kernel)

        # dilated_mid = cv2.dilate(self.intensitymap_mid, kernel, iterations =1)
        # self.intensitymap_mid_inflated = np.array(dilated_mid)
        # self.intensity_mid_pub.publish(self.br.cv2_to_imgmsg(self.intensitymap_mid_inflated, encoding="mono8"))

        self.glass_detect()


    def glass_detect(self):
        # print("Inside Glass detection!")

        # Center of costmap
        center_x = int(self.costmap_shape[0]/2)
        center_y = int(self.costmap_shape[1]/2)
        roi_center_x = int(self.roi_shape[0]/2)
        roi_center_y = int(self.roi_shape[1]/2)
        roi_side = int(self.roi_shape[0]/2)        # roi_side is used to set the range from a center for the roi (center - roi_side, center + roi_side)
        roi_l = int(self.roi_shape[0])

        ## Thresholding the mid intensity map to isolate glass shadows

        intmap_mid_thresholded = copy.copy(self.intensitymap_mid)

        # Thresholding all the objects out of the intensity range of the glass shadow to 0 in the mid map
        # intmap_mid_thresholded will only have white patches in regions falling within intensity thresholds
        intmap_mid_thresholded[intmap_mid_thresholded > self.glass_intensity_upper_th] = 0
        intmap_mid_thresholded[intmap_mid_thresholded < self.glass_intensity_lower_th] = 0

        # Considering the ROI of the thresholded mid map and the raw low map
        intmap_mid_thresholded_roi = intmap_mid_thresholded[int(center_x-roi_side):int(center_x+roi_side), int(center_y-roi_side):int(center_y+roi_side)]
        intmap_low_roi = self.intensitymap_low[int(center_x-roi_side):int(center_x+roi_side), int(center_y-roi_side):int(center_y+roi_side)]

        # Dilate the ROIs
        intmap_mid_thresholded_roi = cv2.dilate(intmap_mid_thresholded_roi, self.uniform_inflation_kernel, iterations =1)
        intmap_low_roi = cv2.dilate(intmap_low_roi, self.uniform_inflation_kernel, iterations =1)

        # Remove all the objects in low ROI from the thresholded mid ROI (isolate the glass shadow)
        intmap_mid_thresholded_roi[intmap_low_roi>1] = 0
        
        # Covert the isolated glass shadow ROI to a binary image        
        _,glass_shadow_roi_bw = cv2.threshold(intmap_mid_thresholded_roi, self.intmap_mid_binary_thresh, 255, cv2.THRESH_BINARY)

        
        # Identify contours in the isolated glass shadow ROI to remove noisy contours
        glass_shadow_cleaned = np.zeros_like(glass_shadow_roi_bw)
        glass_shadow_rgb = cv2.cvtColor(glass_shadow_cleaned, cv2.COLOR_GRAY2RGB)
        line_pt1_roi = np.array([0, 0])
        line_pt2_roi = np.array([0, 0])

        line_pt1_list = []
        line_pt2_list = []

        contours, _ = cv2.findContours(glass_shadow_roi_bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for contour in contours:
          area = cv2.contourArea(contour)
          if area > self.noise_removal_threshold:
            
            
            M = cv2.moments(contour)

            # calculate x,y coordinate of center
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])

            # Linear Extrapolation for planning (wrt ROI)
            norm = math.sqrt((roi_center_x - cX)**2 + (roi_center_y - cY)**2)
            line_pt1_roi = np.array([cX, cY]) + self.line_length * np.array([(cY - roi_center_y)/norm, -(cX - roi_center_x)/norm])
            line_pt2_roi = np.array([cX, cY]) - self.line_length * np.array([(cY - roi_center_y)/norm, -(cX - roi_center_x)/norm])
            delta_x_1 = (line_pt1_roi[0] - roi_center_x)
            delta_y_1 = (line_pt1_roi[1] - roi_center_y)
            delta_x_2 = (line_pt2_roi[0] - roi_center_x)
            delta_y_2 = (line_pt2_roi[1] - roi_center_y)
            line_pt1_cm = np.array([center_x, center_y]) + np.array([delta_x_1, delta_y_1])
            line_pt2_cm = np.array([center_x, center_y]) + np.array([delta_x_2, delta_y_2])
            # print("Point 1 wrt costmap: ", int(line_pt1_cm[0]), int(line_pt1_cm[1]))
            # print("Point 2 wrt costmap: ", int(line_pt2_cm[0]), int(line_pt2_cm[1]))

            line_pt1_list.append(line_pt1_cm)
            line_pt2_list.append(line_pt2_cm)


            # Planning: Convert this augmented ROI to binary
            # cv2.fillPoly(glass_shadow_cleaned , [contour], 255)   # Mark the glass shadow in white
            glass_shadow_cleaned = cv2.line(glass_shadow_cleaned, (int(line_pt1_roi[0]), int(line_pt1_roi[1])), (int(line_pt2_roi[0]), int(line_pt2_roi[1])), 255, thickness=self.line_thickness) # Extrapolated line segment

            
            # Visualization: Highlight the glass shadow, its centroid, draw extrapolated line segment, mark the robot 
            # cv2.drawContours(glass_shadow_rgb, [contour], -1, (255, 255, 0), 2)                             # Glass shadows
            # cv2.circle(glass_shadow_rgb, (cX, cY), 1, (255, 0, 0), -1)                                      # Centroid of glass blobs
            # cv2.line(glass_shadow_rgb, (int(line_pt1_roi[0]), int(line_pt1_roi[1])), (int(line_pt2_roi[0]), int(line_pt2_roi[1])), (0, 0, 255), thickness=self.line_thickness) # Extrapolated line segment
            # cv2.circle(glass_shadow_rgb, (roi_center_x, roi_center_y), 2, (255, 0, 255), -1)                # Robot position
            
            

        # Planning costmap: Add ROI with noise-removed glass shadow and extrapolated line segment to low map
        self.intensitymap_low[int(center_x-roi_side):int(center_x+roi_side), int(center_y-roi_side):int(center_y+roi_side)] = glass_shadow_cleaned + self.intensitymap_low[int(center_x-roi_side):int(center_x+roi_side), int(center_y-roi_side):int(center_y+roi_side)]
        self.glass_costmap = self.intensitymap_low

        # Visualization costmap
        self.viz_costmap = cv2.cvtColor(self.glass_costmap, cv2.COLOR_GRAY2RGB)
        cv2.circle(self.viz_costmap, (center_x, center_y), 2, (255, 0, 255), -1)                # Robot position

        # Draw lines
        for i in range(len(line_pt1_list)):
            cv2.line(self.viz_costmap, (int(line_pt1_list[i][0]), int(line_pt1_list[i][1])), (int(line_pt2_list[i][0]), int(line_pt2_list[i][1])), (0, 0, 255), thickness=self.line_thickness) # Extrapolated line segment

        # Inflate the planning and visualization costmaps
        # self.glass_costmap_inflated = cv2.dilate(self.glass_costmap, self.uniform_inflation_kernel, iterations =1)
        # self.viz_costmap_inflated = cv2.dilate(self.viz_costmap, self.uniform_inflation_kernel, iterations =1)


        # Display
        # cv2.imshow("Noise-removed Glass Blob in ROI.", cv2.resize(glass_shadow_cleaned , (400,400), interpolation = cv2.INTER_AREA))
        # cv2.imshow("Marked robot, glass centroid, extrapolated line.", cv2.resize(glass_shadow_rgb, (400,400), interpolation = cv2.INTER_AREA))
        # cv2.imshow("Planning Costmap", cv2.resize(self.glass_costmap_inflated, (600,600), interpolation = cv2.INTER_AREA))
        # cv2.imshow("Visualization Costmap", cv2.resize(self.viz_costmap_inflated, (600,600), interpolation = cv2.INTER_AREA))

        # cv2.waitKey(1)

        # Eppley Curved-2, Idea factory from 230 secs. Observation: When blob isolation is consistent, the linear extrapolation is also consistent. 



    def tall_obstacle_marker(self, rgb_image, centers):
        # Marking centers red = (0, 0, 255), or orange = (0, 150, 255)
        rgb_image[centers[:, 0], centers[:, 1], 0] = 0
        rgb_image[centers[:, 0], centers[:, 1], 1] = 0
        rgb_image[centers[:, 0], centers[:, 1], 2] = 255
        return rgb_image



class Obstacles():
    def __init__(self):
        # Set of coordinates of obstacles in view
        self.obst = set()
        self.collision_status = False

    # Custom range implementation to loop over LaserScan degrees with
    # a step and include the final degree
    def myRange(self,start,end,step):
        i = start
        while i < end:
            yield i
            i += step
        yield end


    # Callback for LaserScan
    def assignObs(self, msg, config):

        deg = len(msg.ranges)   # Number of degrees - varies in Sim vs real world
        self.obst = set()   # reset the obstacle set to only keep visible objects

        maxAngle = 360
        scanSkip = 1
        anglePerSlot = (float(maxAngle) / deg) * scanSkip
        angleCount = 0
        angleValuePos = 0
        angleValueNeg = 0
        self.collision_status = False
        for angle in self.myRange(0,deg-1,scanSkip):
            distance = msg.ranges[angle]

            if (distance < 0.05) and (not self.collision_status):
                self.collision_status = True
                # print("Collided")
                # reached = False
                # reset_robot(reached)

            if(angleCount < (deg / (2*scanSkip))):
                # print("In negative angle zone")
                angleValueNeg += (anglePerSlot)
                scanTheta = (angleValueNeg - 180) * math.pi/180.0


            elif(angleCount>(deg / (2*scanSkip))):
                # print("In positive angle zone")
                angleValuePos += anglePerSlot
                scanTheta = angleValuePos * math.pi/180.0
            # only record obstacles that are within 4 metres away

            else:
                scanTheta = 0

            angleCount += 1

            if (distance < 4):
                # angle of obstacle wrt robot
                # angle/2.844 is to normalise the 512 degrees in real world
                # for simulation in Gazebo, use angle/4.0
                # laser from 0 to 180


                objTheta =  scanTheta + config.th

                # round coords to nearest 0.125m
                obsX = round((config.x + (distance * math.cos(abs(objTheta))))*8)/8
                # determine direction of Y coord
                
                if (objTheta < 0):
                    obsY = round((config.y - (distance * math.sin(abs(objTheta))))*8)/8
                else:
                    obsY = round((config.y + (distance * math.sin(abs(objTheta))))*8)/8


                # add coords to set so as to only take unique obstacles
                self.obst.add((obsX,obsY))
                


# Model to determine the expected position of the robot after moving along trajectory
def motion(x, u, dt):
    # motion model
    # x = [x(m), y(m), theta(rad), v(m/s), omega(rad/s)]
    x[2] += u[1] * dt
    x[0] += u[0] * math.cos(x[2]) * dt
    x[1] += u[0] * math.sin(x[2]) * dt

    x[3] = u[0]
    x[4] = u[1]

    return x


# Determine the dynamic window from robot configurations
def calc_dynamic_window(x, config):

    # Dynamic window from robot specification
    Vs = [config.min_speed, config.max_speed,
          -config.max_yawrate, config.max_yawrate]

    # Dynamic window from motion model
    Vd = [x[3] - config.max_accel * config.dt,
          x[3] + config.max_accel * config.dt,
          x[4] - config.max_dyawrate * config.dt,
          x[4] + config.max_dyawrate * config.dt]

    #  [vmin, vmax, yawrate min, yawrate max]
    dw = [max(Vs[0], Vd[0]), min(Vs[1], Vd[1]),
          max(Vs[2], Vd[2]), min(Vs[3], Vd[3])]

    # print("Dynamic Window: ", dw)
    return dw


# Calculate a trajectory sampled across a prediction time
def calc_trajectory(xinit, v, y, config):

    x = np.array(xinit)
    traj = np.array(x)  # many motion models stored per trajectory
    time = 0
    while time <= config.predict_time:
        # store each motion model along a trajectory
        x = motion(x, [v, y], config.dt)
        traj = np.vstack((traj, x))
        time += config.dt # next sample

    return traj


# 3===
# Calculate trajectory, costings, and return velocities to apply to robot
def calc_final_input(x, u, dw, config, ob):

    xinit = x[:]
    min_cost = 10000.0
    config.min_u = u
    config.min_u[0] = 0.0
    
    yellow = (0, 255, 255)
    green = (0, 255, 0)
    blue = (255, 0, 0)
    orange = (0, 150, 255)

    count = 0

    config.glass_costmap_inflated = cv2.dilate(config.glass_costmap, config.uniform_inflation_kernel, iterations = 1)
    config.viz_costmap_inflated = cv2.dilate(config.viz_costmap, config.uniform_inflation_kernel, iterations = 1)


    # evaluate all trajectory with sampled input in dynamic window
    for v in np.arange(dw[0], dw[1] + config.v_reso/2, config.v_reso):
        for w in np.arange(dw[2], dw[3] + config.yawrate_reso/2, config.yawrate_reso):
            count = count + 1 
            
            traj = calc_trajectory(xinit, v, w, config)

            # calc costs with weighted gains
            to_goal_cost = config.to_goal_cost_gain * calc_to_goal_cost(traj, config)
            speed_cost = config.speed_cost_gain * (config.max_speed - traj[-1, 3]) # end v should be as close to max_speed to have low cost
            
            traj_cm_col, traj_cm_row = transform_traj_to_costmap(config, traj)
            obs_cost = config.obs_cost_gain * calc_obs_cost(config, traj, traj_cm_col, traj_cm_row)

            if (config.waypoint_curr is not None) and goal_within_fov(config) and \
            np.linalg.norm(np.array([config.x, config.y]) - np.array([config.goalX, config.goalY])) > config.head_to_goal_thresh: # if there is a waypoint in the ref path to follow
                # print("Calculating the ref path cost!")
                # ref_path_cost = config.ref_path_cost_gain * calc_ref_path_follow_cost_1(config, traj)
                ref_path_cost = config.ref_path_cost_gain * calc_ref_path_follow_cost_2(config, traj)     # Milder deviations from current position
            else:
                ref_path_cost = 0
                print("Not following ref path. Heading to final goal!")

            final_cost = to_goal_cost + obs_cost + speed_cost + ref_path_cost
            
            # print(count, "v,w = %.2f %.2f"% (v, w))
            # print("Goal cost = %.2f"% to_goal_cost, "veg_cost = %.2f"% veg_cost, "final_cost = %.2f"% final_cost)
            # print("Goal cost = %.2f"% to_goal_cost, "Ref path cost = %.2f"% ref_path_cost, "speed_cost = %.2f"% speed_cost, "obs_cost = %.2f"% obs_cost, "final_cost = %.2f"% final_cost)

            config.viz_costmap_inflated = draw_traj(config, traj, yellow)

            # search minimum trajectory
            if min_cost >= final_cost:
                min_cost = final_cost
                config.min_u = [v, w]

    traj = calc_trajectory(xinit, config.min_u[0], config.min_u[1], config)
    to_goal_cost = config.to_goal_cost_gain * calc_to_goal_cost(traj, config)
    traj_cm_col, traj_cm_row = transform_traj_to_costmap(config, traj)
    obs_cost_min = config.obs_cost_gain * calc_obs_cost(config, traj, traj_cm_col, traj_cm_row)
    
    if (config.waypoint_curr is not None) and goal_within_fov(config) and \
    np.linalg.norm(np.array([config.x, config.y]) - np.array([config.goalX, config.goalY])) > config.head_to_goal_thresh:
        # print("Calculating the ref path cost!")
        # ref_path_cost = config.ref_path_cost_gain * calc_ref_path_follow_cost_1(config, traj)
        ref_path_cost = config.ref_path_cost_gain * calc_ref_path_follow_cost_2(config, traj)
    else:
        ref_path_cost = 0
        print("Not following ref path. Heading to final goal!")
    
    # print("min_u = %.2f %.2f"% (config.min_u[0], config.min_u[1]), "Goal cost = %.2f"% to_goal_cost, "Ref Path cost = %.2f"% ref_path_cost, "Obs cost = %.2f"% obs_cost_min, "Min cost = %.2f"% min_cost)
    
    config.viz_costmap_inflated = draw_traj(config, traj, green)
    # config.viz_pub.publish(config.br.cv2_to_imgmsg(config.viz_costmap, encoding="bgr8"))
    
    return config.min_u


def goal_within_fov(config):
    x_goal_rob, y_goal_rob = odom_to_robot(config, np.array([config.goalX]), np.array([config.goalY]))
    if(abs(x_goal_rob) > 0.5): 
            goal_direction = math.degrees(math.atan(y_goal_rob/x_goal_rob)) # in deg
            # print("Goal direction: ", goal_direction)

    else:
        if(y_goal_rob > 0): # left
            goal_direction = 90 # in degrees
            # print("Goal is close to being perpendicularly to the left.")

        elif(y_goal_rob < 0): # right
            goal_direction = -90 # in degrees
            # print("Goal is close to being perpendicularly to the right.")

    
    if (abs(goal_direction) <= config.goal_dir_max):
        # print("Goal is within FOV")
        return True
    else:
        print("Goal is not within FOV")
        return False


def waypoint_within_fov(config):
    x_goal_rob, y_goal_rob = odom_to_robot(config, np.array([config.waypoint_curr[0]]), np.array([config.waypoint_curr[1]]))
    if(abs(x_goal_rob) > 0.5): 
            goal_direction = math.degrees(math.atan(y_goal_rob/x_goal_rob)) # in deg
            # print("Goal direction: ", goal_direction)

    else:
        if(y_goal_rob > 0): # left
            goal_direction = 90 # in degrees
            # print("Goal is close to being perpendicularly to the left.")

        elif(y_goal_rob < 0): # right
            goal_direction = -90 # in degrees
            # print("Goal is close to being perpendicularly to the right.")

    
    if (abs(goal_direction) <= config.wp_dir_max):
        # print("Goal is within FOV")
        return True
    else:
        print("Reference waypoint is not within FOV! Disregarding it.")
        return False




# Calculate goal cost via Pythagorean distance to robot
def calc_to_goal_cost(traj, config):
    
    # If-Statements to determine negative vs positive goal/trajectory position
    # traj[-1,0] is the last predicted X coord position on the trajectory
    if (config.goalX >= 0 and traj[-1,0] < 0):
        dx = config.goalX - traj[-1,0]
    elif (config.goalX < 0 and traj[-1,0] >= 0):
        dx = traj[-1,0] - config.goalX
    else:
        dx = abs(config.goalX - traj[-1,0])
    
    # traj[-1,1] is the last predicted Y coord position on the trajectory
    if (config.goalY >= 0 and traj[-1,1] < 0):
        dy = config.goalY - traj[-1,1]
    elif (config.goalY < 0 and traj[-1,1] >= 0):
        dy = traj[-1,1] - config.goalY
    else:
        dy = abs(config.goalY - traj[-1,1])

    # print("dx, dy", dx, dy)
    cost = math.sqrt(dx**2 + dy**2)
    # print("Cost: ", cost)
    return cost


def transform_traj_to_costmap(config, traj):
    # Get trajectory points wrt robot
    traj_odom = traj[:,0:2]
    traj_rob_x = (traj_odom[:, 0] - config.x)*math.cos(config.th) + (traj_odom[:, 1] - config.y)*math.sin(config.th)
    traj_rob_y = -(traj_odom[:, 0] - config.x)*math.sin(config.th) + (traj_odom[:, 1] - config.y)*math.cos(config.th)
    traj_norm_x = (traj_rob_x/config.costmap_resolution).astype(int)
    traj_norm_y = (traj_rob_y/config.costmap_resolution).astype(int)

    # Get traj wrt costmap
    traj_cm_col = config.costmap_shape[0]/2 - traj_norm_y
    traj_cm_row = config.costmap_shape[0]/2 - traj_norm_x

    return traj_cm_col, traj_cm_row


# Function using costmap frame to calculate costs
# def calc_ref_path_follow_cost(config, traj, traj_cm_col, traj_cm_row):
#     # check row value of the reference trajectory's closest pt. This condition checks if the robot has passed the closest point.
#     # Convention: Ref path's closest pt to the robot must be in 0th position. Coordinates should be in (col, row) format.
#     if(config.vlm_ref_path[0, 0] >= int(config.costmap_shape[0]/2)): 
#         # Delete the closest point
#         np.delete(config.vlm_ref_path, 0)

#     ref_pt = config.vlm_ref_path[0] # must be only the COLUMN wrt costmap. TODO: Check this
#     traj_pt = traj_cm_col[int(math.floor(len(traj_cm_col)/2))] # TODO:check if floor function is really needed here. Also, should we choose the mid pt
#     print("Difference between traj's midpt and reference pt: ", abs(ref_pt - traj_pt))

#     # TODO: Check the magnitude of this error and set a gain accordingly.
#     return abs(ref_pt - traj_pt)
    

def calc_ref_path_follow_cost_1(config, traj):
    # Convert current waypoint wrt robot frame
    x_wp_rob , y_wp_rob = odom_to_robot(config, np.array([config.waypoint_curr[0]]), np.array([config.waypoint_curr[1]]))
    x_traj_rob , y_traj_rob = odom_to_robot(config, np.array([traj[-1, 0]]), np.array([traj[-1, 1]]))
    return abs(y_wp_rob - y_traj_rob) # * abs(x_wp_rob - x_traj_rob)


def calc_ref_path_follow_cost_2(config, traj):
    # If using ref path following with averaging
    x_ref_rob, y_ref_rob = odom_to_robot(config, np.array(config.x_ref_odom), np.array(config.y_ref_odom))
    x_traj_rob , y_traj_rob = odom_to_robot(config, np.array([traj[-1, 0]]), np.array([traj[-1, 1]]))

    config.x_ref_max = np.max(x_ref_rob)
    config.y_ref_avg = np.mean(y_ref_rob)
    
    
    return abs(config.y_ref_avg - y_traj_rob) # * abs(x_wp_rob - x_traj_rob)



def calc_obs_cost(config, traj, traj_cm_col, traj_cm_row):
    # NOTE: Planning costmap is set as glass_costmap_inflated
    config.planning_costmap = config.glass_costmap_inflated
    
    
    # # print("Trajectory end-points wrt odom", traj[-1, 0], traj[-1, 1])

    # # Convert traj points to robot frame
    # x_end_odom = traj[-1, 0]
    # y_end_odom = traj[-1, 1]

    # # Trajectory approx mid-points
    # x_mid_odom = traj[int(math.floor(len(traj)/2)), 0]
    # y_mid_odom = traj[int(math.floor(len(traj)/2)), 1]

    # # print(x_end_odom, x_mid_odom)
    # # print("Odometry:", config.x, config.y)

    # x_end_rob = (x_end_odom - config.x)*math.cos(config.th) + (y_end_odom - config.y)*math.sin(config.th)
    # y_end_rob = -(x_end_odom - config.x)*math.sin(config.th) + (y_end_odom - config.y)*math.cos(config.th)
    # x_mid_rob = (x_mid_odom - config.x)*math.cos(config.th) + (y_mid_odom - config.y)*math.sin(config.th)
    # y_mid_rob = -(x_mid_odom - config.x)*math.sin(config.th) + (y_mid_odom - config.y)*math.cos(config.th)

    # # NOTE: int() and floor() behave differently with -ve numbers. int() is symmetric. 
    # cm_col = config.costmap_shape[0]/2 - int(y_end_rob/config.costmap_resolution)
    # cm_row = config.costmap_shape[1]/2 - int(x_end_rob/config.costmap_resolution)
    # cm_mid_col = config.costmap_shape[0]/2 - int(y_mid_rob/config.costmap_resolution)
    # cm_mid_row = config.costmap_shape[1]/2 - int(x_mid_rob/config.costmap_resolution)

    # # print("End point coordinates", cm_col, cm_row)
    # # print("Mid point coordinates", cm_mid_col, cm_mid_row)

    
    # print("traj_odom", traj_odom)
    # print(traj_rob_x, traj_rob_y)
    # print(traj_cm_row, traj_cm_col)

    # Calculate cost based on distance to obstacle
    ob = np.argwhere(config.planning_costmap > config.obs_consideration_thresh) # (row, col) format
    # print("Size of obstacle set:", ob.shape)
    skip_n = 3
    minr = float("inf")

    # Loop through every obstacle in set and calc Pythagorean distance
    # Use robot radius to determine if collision
    for ii in range(0, len(traj[:, 1]), skip_n):
        for i in ob.copy():
            o_row = i[0]
            o_col = i[1]
            dx = traj_cm_col[ii] - o_col
            dy = traj_cm_row[ii] - o_row

            r = math.sqrt(dx**2 + dy**2)

            if r <= config.robot_radius:
                return float("Inf")  # collision

            if minr >= r:
                minr = r
    


    # -----------------------------------------------------------------------------------------------------------


    # NOTE: IN COSTMAP, VALUES SHOULD BE ACCESSED AS (ROW,COL). FOR VIZ, IT SHOULD BE (COL, ROW)! 
    # Sanity Check: Drawing end and mid points
    # config.viz_costmap = cv2.circle(config.viz_costmap, (int(cm_col), int(cm_row)), 1, (255, 255, 255), 1)
    # config.viz_costmap = cv2.circle(config.viz_costmap, (int(cm_mid_col), int(cm_mid_row)), 1, (0, 255, 0), 1)
    
    # print("Value at end-point = ", config.costmap_baselink[int(cm_row), int(cm_col)])
    # print("Max and min of costmap: ", np.max(config.costmap_baselink), np.min(config.costmap_baselink))

    # Cost which only considers trajectory end point
    # veg_cost = config.costmap_baselink_low[int(cm_row), int(cm_col)]
    
    # # Cost which considers trajectory mid point and end point
    # obs_cost = config.glass_costmap_inflated[int(cm_row), int(cm_col)] + config.glass_costmap_inflated[int(cm_mid_row), int(cm_mid_col)]
    

    # return obs_cost
    # print("Obstacle cost: ", 1.0 / minr)
    return 1.0 / minr



def draw_traj(config, traj, color):
    # print("Length of trajectory", len(traj))
    traj_array = np.asarray(traj)
    x_odom_list = np.asarray(traj_array[:, 0])
    y_odom_list = np.asarray(traj_array[:, 1])

    # print(x_odom_list.shape)

    x_rob_list, y_rob_list = odom_to_robot(config, x_odom_list, y_odom_list)
    cm_col_list, cm_row_list = robot_to_costmap(config, x_rob_list, y_rob_list)

    costmap_traj_pts = np.array((cm_col_list.astype(int), cm_row_list.astype(int))).T
    # print(costmap_traj_pts) 

    costmap_traj_pts = costmap_traj_pts.reshape((-1, 1, 2))
    config.viz_costmap_inflated = cv2.polylines(config.viz_costmap_inflated, [costmap_traj_pts], False, color, 1)
    
    return config.viz_costmap_inflated




# NOTE: x_odom and y_odom are numpy arrays
def odom_to_robot(config, x_odom, y_odom):
    
    # print(x_odom.shape)
    # print(round(config.x, 2), round(config.y, 2))
    x_rob_odom_list = np.asarray([round(config.x, 2) for i in range(x_odom.shape[0])])
    y_rob_odom_list = np.asarray([round(config.y, 2) for i in range(y_odom.shape[0])])

    x_rob = (x_odom - x_rob_odom_list)*math.cos(config.th) + (y_odom - y_rob_odom_list)*math.sin(config.th)
    y_rob = -(x_odom - x_rob_odom_list)*math.sin(config.th) + (y_odom - y_rob_odom_list)*math.cos(config.th)
    # print("Trajectory end-points wrt robot:", x_rob, y_rob)

    return x_rob, y_rob


def robot_to_costmap(config, x_rob, y_rob):

    costmap_shape_list_0 = [config.costmap_shape[0]/2 for i in range(y_rob.shape[0])]
    costmap_shape_list_1 = [config.costmap_shape[1]/2 for i in range(x_rob.shape[0])]

    # y_list = [math.floor(y/config.costmap_resolution) for y in y_rob]
    # x_list = [math.floor(x/config.costmap_resolution) for x in x_rob]

    y_list = [int(y/config.costmap_resolution) for y in y_rob]
    x_list = [int(x/config.costmap_resolution) for x in x_rob]

    cm_col = np.asarray(costmap_shape_list_0) - np.asarray(y_list)
    cm_row = np.asarray(costmap_shape_list_1) - np.asarray(x_list)
    # print("Costmap coordinates of end-points: ", (int(cm_row), int(cm_col)))

    return cm_col, cm_row


# Begin DWA calculations
def dwa_control(x, u, config, ob):
    # Dynamic Window control

    dw = calc_dynamic_window(x, config)

    u = calc_final_input(x, u, dw, config, ob)

    return u


# Determine whether the robot has reached its goal
def atGoal(config, x):
    # check at goal
    if math.sqrt((x[0] - config.goalX)**2 + (x[1] - config.goalY)**2) <= config.robot_radius:
        return True
    return False

def crossed_current_waypoint(config, x):
    # x_wp_rob, y_wp_rob = odom_to_robot(config, np.array([config.waypoint_curr[0]]), np.array([config.waypoint_curr[1]]))
    
    if (math.sqrt((x[0] - config.waypoint_curr[0])**2 + (x[1] - config.waypoint_curr[1])**2) <= config.robot_radius):
        return True
    return False


def main(args=None):
    print(__file__ + " start!!")

    rclpy.init(args=args)
    node = rclpy.create_node('planner_spot')
    
    config = Config(node)
    obs = Obstacles()

    node.create_subscription(Odometry, "/spot/odometry", config.assignOdomCoords, 10)
    node.create_subscription(LaserScan, "/scan", lambda msg: obs.assignObs(msg, config), 10)
    node.create_subscription(Twist, '/target/position', config.target_callback, 10)
    node.create_subscription(PoseArray, '/reference_path', config.ref_path_callback, 10)

    # Lidar Intensity Map subscriber
    node.create_subscription(OccupancyGrid, "/intensity_map_mid", config.intensity_map_mid_cb, 10)
    node.create_subscription(OccupancyGrid, "/intensity_map_low", config.intensity_map_low_cb, 10)
    node.create_subscription(OccupancyGrid, "/intensity_map_high", config.intensity_map_high_cb, 10)

    pub = node.create_publisher(Twist, "/spot/cmd_vel", 1)
    print("Publishing to /spot/cmd_vel")

    speed = Twist()
    
    # initial state [x(m), y(m), theta(rad), v(m/s), omega(rad/s)]
    x = np.array([config.x, config.y, config.th, 0.0, 0.0])
    
    # initial linear and angular velocities
    u = np.array([0.0, 0.0])


    # runs until terminated externally
    config.flag = 0
    while rclpy.ok():

        rclpy.spin_once(node, timeout_sec=0.01)

        # Initial
        if config.goalX == 0.0006 and config.goalY == 0.0006:
            # print("Initial condition")
            speed.linear.x = 0.0
            speed.angular.z = 0.0
            x = np.array([config.x, config.y, config.th, 0.0, 0.0])
        
        # Pursuing but not reached the goal
        elif (atGoal(config,x) == False): 

            # Check if the current waypoint has been crossed. If yes, shift to the next waypoint in the ref path
            if (len(config.ref_path) > 0) and (config.waypoint_curr is not None):
                if (crossed_current_waypoint(config, x) == True):
                    index = config.ref_path.index(config.waypoint_curr)
                    if index != 0:
                        config.waypoint_curr = config.ref_path[index-1]
                    else:
                        config.waypoint_curr = None
                        print("Reference path is over!")

            
            u = dwa_control(x, u, config, obs.obst)

            x[0] = config.x
            x[1] = config.y
            x[2] = config.th
            x[3] = u[0]
            x[4] = u[1]
            speed.linear.x = x[3]
            speed.angular.z = x[4]


        # If at goal then stay there until new goal published
        else:
            print("Goal reached!")
            speed.linear.x = 0.0
            speed.angular.z = 0.0
            x = np.array([config.x, config.y, config.th, 0.0, 0.0])
        
        config.viz_pub.publish(config.br.cv2_to_imgmsg(config.viz_costmap_inflated, encoding="bgr8"))
        pub.publish(speed)
        time.sleep(0.05)

    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()



if __name__ == '__main__':
    main()

# A Python Framework for Event Motion Compensation
1. The idea originally comes from the paper [Event-Based Motion Segmentation by Motion Compensation]
2. The pipeline needs user to manually to set the number of clusters. For instance, ```python train.py --scene fan --K 3 --no-per-cluster```
3. The pipeline add some spatial regularization. I implemented it firstly using no regularization, but end up with a result where all clusters covers the whole scene. So I add some spatial regularization to control the clusters to cover a part of the scene, thus implement the fact that each cluster truly represents a motion in the scene.
4. The pipeline first try to put each event into a cluster, and then use IWE CMAX method to find the best motion for each cluster.
5. And I set a noise channel to deal with unsatisfactable event clustering. For events can not fit into any cluster, we put it into noisy channel.

## Problem
1. The result is not good enough for reconstruction system.
2. The K-means algorithm is not fast enough for now, just to validate the algorithm pipeline for now.
3. The accuracy is still blurry and the event is not well segmented.
4. The event only provide edge information, which is not enough for reconstruction system.

## Result
All data collected below are collected using Prophesee EVK4 camera.
1. a rotating fan with K set to 3, white events represent noise channel.

    <img src="./assets/fan.png" width="400">

2. a moving arm in front of the EVK4 camera with K set to 3

    <img src="./assets/moving_arms.png" width="400">

3. two waving hands in opposite direction with K set to 3

    <img src="./assets/waving_hands.png" width="400">'
    

## Declaration
The code borrows the idea from https://github.com/remindof/EV-MotionSeg. And the coding is completed with Claude Opus's help. And different from the https://github.com/theodorun/Implementation-Event-Based-Motion-Segmentation-by-Motion-Compensation implementation which use ROS to develop the algorithm for DVS data, which has much lower resolution than EVK4.
The algorithm here does not contain any collection code. For collector system, please refer to our project of real-time collector for Trigger-Synchronized Event-RGBD System. https://github.com/haoming-Yu/Event-RGBD-Collector. The collector system is for Prophesee EVK4 camera and ORBBEC RGBD Femote Bolt Camera.

## TODO
1. Optimize the code to enable it to run on GPU acceleration. In other words, make it real-time.
2. Check the code and increase the accuracy by using different method of regularization during optimization.
3. Use different optimizer to enable faster convergence.
4. Develop some method to determine the number of clusters automatically and resonably.
5. Test it on more general scenes.
6. Find a way to use it into a system to make it enhance the performance of frame-based camera, which has better accuracy of color measurement but lower time resolution. For now, the edge-based detection can not be integrated into a system directly.

## Requirements
Nothing special, just pytorch and general libs like tqdm.
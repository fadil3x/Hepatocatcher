Mouhamadou Falilou Niang
Python Project
December 9th 2024

Smart Filter Project Presentation: Hepatocatcher. 

Description 

I am proposing a smart filter for histology images called Hepatocatcher. As the name 
suggests, it is meant to identify and count hepatocytes which are cells present in the liver. 
Using this filter can facilitate liver-related studies for scientists to monitor any change or 
phenomenon occurring in the liver. 

Major Steps: 
• Step 1) Image Segmentation 
o Through segmentation we can identify the hepatocytes from tissue cells  
• Step 2) Edge Detection 
o Using edge detection, we can highlight the hepatocyte cells to be more visible. 
• Step 3) Image Classification 
o  Using image classification of the segmented and edge-detected regions to 
confirm whether they are hepatocytes or other cell types, ensuring accurate 
counting. 

Expected Output: 
A filtered histology image with hepatocytes highlighted and another where the hepatocytes 
are marked in green and a displayed count of the identified hepatocytes. 
Limitations: 
The filter's accuracy may decrease with significant variations in staining intensity. 
Overlapping cells or objects in the image may also pose challenges for accurate segmentation 
and classification

**Additional Information
As of November 28th, 2026 I have upscaled the project from my Computer Vision Final Exam Project by reworking it in python which offers:
-A French/English display
-A more interactive and userfriendly UI for better understanding and control of the filter
-A launcher
-The conversion of the project to a py file instead of a jupyter notebook to make it for flexible to future modifications

***Things to consider adding
Much larger sample of test images
Rework of the original video since I am no longer constrained by the time limit of 1 min imposed by Dr.Hernandez
Recording a demo of Hepatocatcher V2.

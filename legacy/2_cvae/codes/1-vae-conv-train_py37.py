# activate theano on gpu
#import os;
#os.environ['THEANO_FLAGS'] = "device=gpu";
#import theano;
#theano.config.floatX = 'float32';

#import os
#os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
# The GPU id to use, usually either "0" or "1"
#os.environ["CUDA_VISIBLE_DEVICES"]="1,0" 

# command: python 1-vae-conv-train.py ./../../preprocessing/results/data.h5 0.2 'N' 1 1 3 '[16,16,16]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 0 150 1 './../'   

from ast import literal_eval
import numpy as np
import sys, os, re, math
import h5py
from vae_conv_py37 import conv_variational_autoencoder
from keras import backend as K
from sklearn.model_selection import train_test_split

if len(sys.argv) == 19:
        input_array = str(sys.argv[1])
        fra_val = float(sys.argv[2])
        flatten = str(sys.argv[3])
        channels = int(sys.argv[4])
        num_batch = int(sys.argv[5])
        conv_layers = int(sys.argv[6])
        feature_maps = literal_eval(sys.argv[7])
        filter_shapes = literal_eval(sys.argv[8])
        strides = literal_eval(sys.argv[9])
        dense_layers = int(sys.argv[10])
        dense_neurons = literal_eval(sys.argv[11])
        dense_dropouts = literal_eval(sys.argv[12])
        latent_dim = int(sys.argv[13])
        epoch_start = int(sys.argv[14])
        epoch_end = int(sys.argv[15])
        epoch_stride = int(sys.argv[16])
        row = int(sys.argv[17])
        outdir = str(sys.argv[18])
else:
        input_array = str(input("Please enter input array file: "))
        fra_val = float(input("Please enter fraction of input data for validation: ")) 
        flatten = str(input("Please enter if wish to flatten input data (Y/N): "))
        channels = int(input("Please enter number of channels: "))
        num_batch = int(input("Please enter number of batches: "))
        conv_layers = int(input("Please enter number of conv layers: "))
        feature_maps = list(input("Please enter feature maps [xx,xx,xx ...]: "))
        filter_shapes = list(input("Please enter filter shapes [xx,xx,xx ...]: "))
        strides = list(input("Please enter strides [xx,xx,xx ...]: "))
        dense_layers = int(input("Please enter number of dense layers: "))
        dense_neurons = list(input("Please enter dense neurons: "))
        dense_dropouts = list(input("Please enter dense dropouts: "))
        latent_dim = int(input("Please enter latent dimension: "))
        epoch_start = int(input("Please enter starting epoch number: "))
        epoch_end = int(input("Please enter ending epoch number: "))
        epoch_stride = int(input("Please enter stride between epoches (number of epochs to train for each time, default is 1): "))
        row = int(input("Please enter the number of rows:"))
        outdir = str(input("Please enter output directory:"))

output_log = outdir+"/1-vae-conv-train.log"
logfile = open(output_log, "w+")
logfile.write("Input array file: "+input_array+"\n")
logfile.write("Fraction of input data for validation: "+str(fra_val)+"\n")
logfile.write("Flatten input data (Y/N): "+flatten+"\n")
logfile.write("Number of channels: "+str(channels)+"\n")
logfile.write("Number of batches: "+str(num_batch)+"\n")
logfile.write("Number of conv layers: "+str(conv_layers)+"\n")
logfile.write("Feature maps: "+str(feature_maps)+"\n")
logfile.write("Filter shapes: "+str(filter_shapes)+"\n")
logfile.write("Strides: "+str(strides)+"\n")
logfile.write("Number of dense layers: "+str(dense_layers)+"\n")
logfile.write("Dense neurons: "+str(dense_neurons)+"\n")
logfile.write("Dense dropouts: "+str(dense_dropouts)+"\n")
logfile.write("Latent dimension: "+str(latent_dim)+"\n")
logfile.write("Starting epoch number: "+str(epoch_start)+"\n")
logfile.write("Ending epoch number: "+str(epoch_end)+"\n")
logfile.write("Stride between epoches (number of epochs to train for each time, default is 1): "+str(epoch_stride)+"\n")
logfile.write("The number of row:"+str(row)+"\n")
logfile.write("Output directory: "+outdir+"\n\n") 
logfile.close()
        
# create output folders
path_1 = outdir+'/model'
path_2 = outdir+'/hist'
path_3 = outdir+'/fig'
if not os.path.exists(path_1):
   os.mkdir(path_1, mode=0o755);
if not os.path.exists(path_2):
   os.mkdir(path_2, mode=0o755);
if not os.path.exists(path_3):
   os.mkdir(path_3, mode=0o755);

# read input array 
hfin_array = h5py.File(input_array, 'r') 
keys_list = list(hfin_array.keys()) 
keys_str = ' '.join([str(elem) for elem in keys_list])  
array_f_int = np.array(hfin_array[keys_str][:]) 
print('Initial matrix array dimension:', np.shape(array_f_int)); 
#print(array_f_int.shape[0], array_f_int.shape[1]) 
# num_frames = int(array_f_int.shape[0]/array_f_int.shape[1]) 
num_frames = int(array_f_int.shape[0]/row) 
col = array_f_int.shape[1]  
# col = row 
# array_f = np.reshape(array_f_int, (num_frames, row, col));
array_f = np.reshape(array_f_int, (num_frames, row, col));
print('Final matrix array dimension:', np.shape(array_f)) 
x_raw = array_f[0:]; 
#print "Dataset dimension:", np.shape(x_raw);

# processing input data;
# padding; 
if (row%2 == 0):
    pad_row = 0
else:
    pad_row = 1
    
if (col%2 == 0):
    pad_col = 0
else:
    pad_col = 1
row_dim_array = row + pad_row;    
col_dim_array = col + pad_col;  

# reshape data according to the choice of flattening;
if flatten == 'N':
    new_shape = (len(x_raw),row_dim_array,col_dim_array)  
if flatten == 'Y':
    new_shape = (len(x_raw),row_dim_array*col_dim_array)
add_zero = np.zeros(new_shape,dtype = x_raw.dtype);        
if flatten == 'N':
    add_zero[0:x_raw.shape[0],0:x_raw.shape[1],0:x_raw.shape[2]] = x_raw 
if flatten == 'Y':
    add_zero[0:x_raw.shape[0],0:x_raw.shape[1]] = x_raw 
x_raw = add_zero;

#normalize the input data
x_raw_normalize = x_raw.astype('float32') / np.amax(x_raw);

# partition the data;
print ("Splitting the input data into a training and a validation set.")
X_train, X_val, train_ground, val_ground = train_test_split(x_raw_normalize, x_raw_normalize, test_size=fra_val, random_state=42)
print ("Training set: ", np.shape(X_train))
print ("Validation set: ", np.shape(X_val), "\n")

# start variational autoencoder - convolutional;     
# reshape to 4d tensors;
image_size = X_train.shape[-2:];
if K.image_data_format() == 'th' or K.image_data_format() == 'channels_first':
   tensor_shape = (1,image_size[0],image_size[1])
else:
   tensor_shape = (image_size[0],image_size[1],1)
X_train = X_train.reshape((X_train.shape[0],) + tensor_shape);
X_val = X_val.reshape((X_val.shape[0],) + tensor_shape);
print ("Reshaped training data set: ", np.shape(X_train))
print ("Reshaped validation data set: ", np.shape(X_val), "\n")    
        
# build autoencoder;
print ("Building variational autoencoder.");
# set up parameter;
feature_maps = feature_maps[0:conv_layers];
filter_shapes = filter_shapes[0:conv_layers];
strides = strides[0:conv_layers];
batch_size = int(math.ceil(num_frames/num_batch)) #divide number of frames into smaller batches
autoencoder = conv_variational_autoencoder(image_size,channels,conv_layers,feature_maps,
           filter_shapes,strides,dense_layers,dense_neurons,dense_dropouts,latent_dim);  
    
# train and save;
for i in range (epoch_start, epoch_end):    
    if i == 0:       
       print("Skipping - no previous saved file to load")
    # load model; 
    else:        
       autoencoder.load(path_1+"/model_%i" %i)
    # train model;   
    autoencoder.train(X_train[0:],batch_size,epochs=epoch_stride,
              validation_data=(X_val[0:]), checkpoint=False,filepath=outdir+'/savedweights-debug.dat');  
    # save model;  
    autoencoder.save(filepath=path_1+"/model_%i" %(i+1));
    # save loss over train & validation;
    np.savetxt(path_2+'/history.losses_%i' %(i+1), autoencoder.history.losses, delimiter=',');
    np.savetxt(path_2+'/history.val_losses_%i' %(i+1), autoencoder.history.val_losses, delimiter=',');
    print('Completed %i epochs' % ((i+1)*epoch_stride));   

# compile loss value; 
hist = np.zeros(((epoch_end-epoch_start),3));
for i in range ((epoch_start+1), (epoch_end+1)):
  hist_loss = np.loadtxt(path_2+"/history.losses_%i" %i);
  hist_val_loss = np.loadtxt(path_2+"/history.val_losses_%i" %i);
  tmp = np.array([i, hist_loss, hist_val_loss]);
  hist[i-1] = tmp;   
np.savetxt(path_2+'/hist_tot', hist, delimiter=' ');

# plot train & validation loss;
import matplotlib.pyplot as plt; 
plt.switch_backend('agg');
plt.semilogx(hist[:, 0], hist[:, 1], color="blue", linewidth=2, linestyle="-", label="Train");
plt.semilogx(hist[:, 0], hist[:, 2], color="red",  linewidth=2, linestyle="--", label="Validation");
plt.xlabel('Epoch #')
plt.ylabel('Loss')
plt.legend(loc='upper right');
plt.savefig(path_3+'/history.png', dpi=600);
plt.clf();


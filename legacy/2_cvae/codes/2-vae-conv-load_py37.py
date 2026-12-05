# activate theano on gpu
#import os;
#os.environ['THEANO_FLAGS'] = "device=gpu";
#import theano;
#theano.config.floatX = 'float32';

#import os
# The GPU id to use, usually either "0" or "1"
#os.environ["CUDA_VISIBLE_DEVICES"]="1,0" 

# command: python 2-vae-conv-load.py ./../../preprocessing/results/data.h5 ./../../preprocessing/results/native_contact.txt 0.2 'N' 1 1 3 '[16,16,16]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 1 4 1 './../'      

from ast import literal_eval
import numpy as np
import sys, os, re, math
import h5py
from vae_conv_py37 import conv_variational_autoencoder
from keras import backend as K
from scipy.stats import norm
from sklearn.model_selection import train_test_split

if len(sys.argv) == 20:
        input_array = str(sys.argv[1])
        label_data = str(sys.argv[2])
        fra_val = float(sys.argv[3])
        flatten = str(sys.argv[4])
        channels = int(sys.argv[5])
        num_batch = int(sys.argv[6])
        conv_layers = int(sys.argv[7])
        feature_maps = literal_eval(sys.argv[8])
        filter_shapes = literal_eval(sys.argv[9])
        strides = literal_eval(sys.argv[10])
        dense_layers = int(sys.argv[11])
        dense_neurons = literal_eval(sys.argv[12])
        dense_dropouts = literal_eval(sys.argv[13])
        latent_dim = int(sys.argv[14])
        epoch_select_initial = int(sys.argv[15])
        epoch_select_final = int(sys.argv[16])
        load_step = int(sys.argv[17])
        row = int(sys.argv[18])
        outdir = str(sys.argv[19])
else:
        input_array = str(input("Please enter input array file: "))
        label_data = str(input("Please enter input dat file for labeling: "))
        fra_val = float(input("Please enter fraction of frames for validation: "))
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
        epoch_select_initial = int(input("Please enter selected initial model (i.e. initial parameter set): "))
        epoch_select_final = int(input("Please enter selected final model (i.e. final parameter set): "))
        load_step = int(input("Please enter stride to load model: "))
        row = int(input("Please enter the number of rows:"))
        outdir = str(input("Please enter output directory: "))

output_log = outdir+"/2-vae-conv-load.log"
logfile = open(output_log, "w+")
logfile.write("Input array file: "+input_array+"\n")
logfile.write("Input dat file for labeling: "+label_data+"\n")
logfile.write("Fraction of frames for validation: "+str(fra_val)+"\n")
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
logfile.write("Initial model/epoch (i.e. initial parameter set): "+str(epoch_select_initial)+"\n")
logfile.write("Ending epoch number: "+str(epoch_select_final)+"\n")
logfile.write("Stride to load model: "+str(load_step)+"\n")
logfile.write("The number of row:"+str(row)+"\n")
logfile.write("Output directory: "+outdir+"\n\n") 
logfile.close()

# create output folders
path_1 = outdir+'/model'
path_3 = outdir+'/fig'
path_4 = outdir+'/imgs'
if not os.path.exists(path_1):
    os.mkdir(path_1);
if not os.path.exists(path_3):
    os.mkdir(path_3);
if not os.path.exists(path_4):
    os.mkdir(path_4);

# load data for labeling;
label = np.loadtxt(label_data)
# read input array 
hfin_array = h5py.File(input_array, 'r') 
keys_list = list(hfin_array.keys()) 
keys_str = ' '.join([str(elem) for elem in keys_list])  
array_f_int = np.array(hfin_array[keys_str][:]) 
print('Initial matrix array dimension:'), np.shape(array_f_int); 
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

# process of input data;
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
label = label[:len(x_raw)]

# partition the data;
print ("Splitting the input data into a training and a validation set.")
X_train, X_val, label_train, label_val = train_test_split(x_raw_normalize, label, test_size=fra_val, random_state=42)
print ("Training set: {}".format(np.shape(X_train)))
print ("Validation set: {}\n".format(np.shape(X_val)))

# save the labeling for the training and validation sets
np.savetxt(path_4+'/train_label.out', label_train, fmt='%f');
np.savetxt(path_4+'/val_label.out', label_val, fmt='%f');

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
print ("Building variational autoencoder.")
# set up parameter;
feature_maps = feature_maps[0:conv_layers];
filter_shapes = filter_shapes[0:conv_layers];
strides = strides[0:conv_layers];
autoencoder = conv_variational_autoencoder(image_size,channels,conv_layers,feature_maps,
           filter_shapes,strides,dense_layers,dense_neurons,dense_dropouts,latent_dim); 
### everything is the same as in 1-vae-conv-train.py up to this point

# load data to analyze;
conv_full_train = X_train[0:];
conv_full_val = X_val[0:];

# pixel size of decoded figure; 
row_dim = row_dim_array-pad_row;        
col_dim = col_dim_array-pad_col;

np.savetxt(path_4+'/original_train.out', np.reshape(conv_full_train[:, 0:row_dim, 0:col_dim, :],
           (len(conv_full_train), (row_dim*col_dim))), fmt='%f');

np.savetxt(path_4+'/original_val.out', np.reshape(conv_full_val[:, 0:row_dim, 0:col_dim, :],
           (len(conv_full_val), (row_dim*col_dim))), fmt='%f');

# start loading;

for load in range(epoch_select_initial, epoch_select_final+1, load_step):
    print ("**********************************************Loading", load);
    # loading model;
    autoencoder.load(path_1+"/model_%i" %load);    
    ####################################################################
    print ("Decode image for training data")
    # decode images;         
    decoded_imgs_full = autoencoder.decode(conv_full_train);
    # save decoded arary to file;    
    np.savetxt(path_4+'/decoded_train_%i.out' %load, np.reshape(decoded_imgs_full[:, 0:row_dim, 0:col_dim, :], 
                (len(decoded_imgs_full), (row_dim*col_dim))), fmt='%f');   
    ####################################################################
    print ("Decode image for validation data")
    # decode images;         
    decoded_imgs_full = autoencoder.decode(conv_full_val);
    # save decoded arary to file;    
    np.savetxt(path_4+'/decoded_val_%i.out' %load, np.reshape(decoded_imgs_full[:, 0:row_dim, 0:col_dim, :], 
                (len(decoded_imgs_full), (row_dim*col_dim))), fmt='%f');   
    
	####################################################################    
    print ("Encode image for training data")
    # encode images; 
    # project inputs on the latent space;
    x_encoded = autoencoder.return_embeddings(conv_full_train);
    # save encoded array to files ;   
    np.savetxt(path_4+'/encoded_train_%i.out' %load, x_encoded, fmt='%f');
    ####################################################################    
    print ("Encode image for validation data")
    # encode images; 
    # project inputs on the latent space;
    x_encoded = autoencoder.return_embeddings(conv_full_val);
    # save encoded array to file ;   
    np.savetxt(path_4+'/encoded_val_%i.out' %load, x_encoded, fmt='%f');
    
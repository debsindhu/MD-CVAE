molecules demo includes:  

1. preprocessing: 

	- 1.1 handles multiple trajectories 
	- 1.2 rmsd 
	- 1.3 native contact 
	- 1.4 distance matrix 
	- 1.5 hd5y write/ read 
	- 1.6 rg 
	- 1.7 sasa 
	- 1.8 dihedral angle 

2. cvae:  

	- 1.1 train 
	- 1.2 load   
	- 1.3 loss (training and validation) data 
	- 1.4 saved model 
	- 1.5 encoded space 
	- 1.6 decoded data 
	- 1.7 label according to suffle     

3. postprocessing:  

	- 1.1 loss plot 
	- 1.2 original vs decoded plot 
	- 1.3 tsne calcualation  
	- 1.4 tsne plot 
	- 1.5 encoded space plot 
	- 1.6 frame selection  

4. dependencies:  

	- 4.1 cvae:  

		- 4.1.1.1 python: 2.7 
			- note: please use vitual environment to use python 2 on machine running on python 3: ('conda create --name py2 python=2.7')    
		- 4.1.1.1 python: 3.7 
			- note: please use vitual environment to use python 3 on machine running on python 3: ('conda create --name py3 python=3.7')   
		- 4.1.2 keras: 2.3.1 ('pip install keras==2.3.1')  
		- 4.1.3 tensorflow: 2.0.0 ('sudo pip install tensorflow==2.0.0')  
		- 4.1.4 numpy: 1.16.6 ('conda install numpy==1.16.6')   
		- 4.1.5 sklearn: 0.20.4 ('pip install -U scikit-learn')    
		- 4.1.6 matplotlib ('pip install matplotlib')  
		- 4.1.7 h5py ('pip install h5py==2.10.0')   

	- 4.2 preprocessing: 

		- 4.2.1 mdanalysis: 1.0.1 
		- 4.2.2 numpy: 1.20.0  
		- 4.2.3 mdtraj: 1.9.5 

	- 4.3 postprocessing:  

		- 4.3.1 sklearn: 0.24.1   

	- 4.4 additional: 

		- 4.4.1 to use both version of python on jupyter notebook: 
			- step1: 'python2 -m pip install ipykernel' 
			- step2: 'python2 -m ipykernel install --user'   

5. to run cvae:    

	- 5.1 training: python filename.py input_array fra_val flatten channels num_batch conv_layers feature_maps filter_shapes strides dense_layers dense_neurons dense_dropouts latent_dim epoch_start epoch_end epoch_stride row outdir  
		- python 3.7: 
			- example: python 1-vae-conv-train_py37.py ./../../1_preprocessing/results/data_sys_all.h5 0.2 'N' 1 100 3 '[64,64,64]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 0 4 1 50 './../'   
		- python 2.7: 
			- example: python 1-vae-conv-train_py27.py ./../../1_preprocessing/results/data_sys_all.h5 0.2 'N' 1 100 3 '[64,64,64]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 0 4 1 './../'   

	- 5.2 laoding: python filename.py input_array label fra_val flatten channels num_batch conv_layers feature_maps filter_shapes strides dense_layers dense_neurons dense_dropouts latent_dim epoch_start epoch_end epoch_stride row outdir   
		- python 3.7: 
			- example: python 2-vae-conv-load_py37.py ./../../1_preprocessing/results/data_sys_all.h5 ./../../1_preprocessing/results/stack_native_contact_sys_all.txt 0.2 'N' 1 100 3 '[64,64,64]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 1 4 1 50 './../'      
		- python 2.7: 
			- example: python 2-vae-conv-load_py27.py ./../../1_preprocessing/results/data_sys_all.h5 ./../../1_preprocessing/results/stack_native_contact_sys_all.txt 0.2 'N' 1 100 3 '[64,64,64]' '[(2,2),(2,2),(2,2)]' '[(1,1),(2,2),(1,1)]' 1 '[16]' '[0]' 3 1 4 1 './../' 


		all_label_sys_%i.txt


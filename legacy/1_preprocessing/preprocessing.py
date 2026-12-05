import MDAnalysis.analysis.rms
from MDAnalysis.analysis import contacts 
from MDAnalysis.analysis import distances 
from MDAnalysis.analysis import dihedrals     
import numpy as np
import mdtraj as md 
import matplotlib.pyplot as plt 
import h5py  




class Preprocessing:  
      
    # init method or constructor   
    def __init__(self, data_path = "./data/", result_path= "./results/",traj_start = 1, traj_end = 7, traj_stride = 1 ,frame_stride = 10, sys_id = 3,
                    pdb_filename = "fspeptide.pdb", trajectory_filename = "trajectory", trajectory_extention = ".xtc", first_index = ""):  
        self.data_path = data_path  
        self.result_path = result_path
        self.traj_start = traj_start # starting trajectory (for multiple trajectories)   
        self.traj_end = traj_end # ending trajectory (for multiple trajectories)      
        self.traj_stride = traj_stride # stride of trajectory (for multiple trajectories)    
        self.frame_stride = frame_stride # stide of frames in individual trajectory 
        self.sys_id = sys_id # id of system 

        self.trajectory_filename = trajectory_filename
        self.trajectory_extention = trajectory_extention
        self.pdb_filename = pdb_filename
        self.first_index = first_index
        self.u_total = {}

        self.ref = MDAnalysis.Universe(self.data_path + self.pdb_filename, self.data_path + self.trajectory_filename+self.first_index+self.trajectory_extention)

        for n_traj in range (self.traj_start, self.traj_end, self.traj_stride):     
            self.u_total[n_traj] = MDAnalysis.Universe(self.data_path + self.pdb_filename, self.data_path + self.trajectory_filename + str(n_traj) + self.trajectory_extention )     
            print("trajectory no:", n_traj, ", length of trjectory:", int(len(self.u_total[n_traj].trajectory)/int(self.frame_stride)))

    # calculating rmsd
    def calculate_rmsd(self, select="backbone"):
        
        
        # specifying refernce frame 
        ref = self.ref       
        len_traj = 0 
        # interating over trajectories 
        for n_traj in range (self.traj_start, self.traj_end, self.traj_stride):     
            #u = MDAnalysis.Universe(self.data_path + self.pdb_filename, self.data_path + self.trajectory_filename + str(n_traj) + self.trajectory_extention )     
            #print("trajectory no:", n_traj, ", length of trjectory:", int(len(u.trajectory)/int(self.frame_stride)))

            # running rmsd calculation 
            u = self.u_total[n_traj]
            R = MDAnalysis.analysis.rms.RMSD(u, ref, select)    
            R.run()      

            # plotting rmsd   
            rmsd = R.rmsd.T # transpose is easier for plotting  
            frame_sys = rmsd[0]+len_traj  
            frame_sys = np.reshape((frame_sys), (len(frame_sys), 1))  
            system = np.ones(len(frame_sys))*self.sys_id   
            system = np.reshape((system), (len(system), 1))  
            frame = np.hstack((frame_sys, system))      
            len_traj = len_traj + len(u.trajectory) 

            # saving rmsd  
            np.savetxt(self.result_path + 'rmsd_%i.txt' %n_traj, rmsd.T[::int(self.frame_stride)])    
            np.savetxt(self.result_path + 'frame_%i.txt' %n_traj, frame[::int(self.frame_stride)])   

    def combined_rmsd(self):

        for n_traj in range(self.traj_start, self.traj_end, self.traj_stride):

            #print("stacking rmsd:", n_traj);   
            fin = open(self.result_path + 'rmsd_%i.txt' %n_traj, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_rmsd_sys_%i.txt' %self.sys_id, "a");  
            fout.write(data1)
            fout.close()

    def combined_frame(self):

        for n_traj in range(self.traj_start, self.traj_end, self.traj_stride):    
            #print("stacking frame:", n_traj);   
            fin = open(self.result_path + 'frame_%i.txt' %n_traj, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_frame_sys_%i.txt' %self.sys_id, "a");  
            fout.write(data1)
            fout.close() 

    def plot_rmsd(self):

        rmsd = np.loadtxt(self.result_path + 'stack_rmsd_sys_%i.txt' %self.sys_id)  
        frame = np.loadtxt(self.result_path + 'stack_frame_sys_%i.txt' %self.sys_id)    
        rmsd = rmsd.T  
        fig = plt.figure(figsize=(16,8)) 
        ax = fig.add_subplot(111)
        ax.plot(frame[0:], rmsd[2], 'k-',  label="all")
        ax.legend(loc="best")  
        #ax.set_xlabel("time (ps)") 
        ax.set_xlabel("time (frame)")   
        ax.set_ylabel(r"RMSD ($\AA$)")  
        #plt.xlim(0, 500000)    
        plt.ylim(2, 10) 
        return plt

    def calculate_native_contact(self, sel_1 ="name CA", sel_2 = "name CA"):

        len_traj = 0 


        # iterating over trajectories 
        for n_traj in range (self.traj_start, self.traj_end, self.traj_stride):    
            #u = MDAnalysis.Universe(self.data_path + self.pdb_filename, self.data_path + self.trajectory_filename + str(n_traj) + self.trajectory_extention )    
            #print("trajectory no:", n_traj, ", length of trjectory:", int(len(u.trajectory)/int(self.frame_stride)))  
            u = self.u_total[n_traj]  
            len_traj = len_traj + len(u.trajectory) 
            # reference groups (first frame of the trajectory, but could also use a separate PDB, eg crystal structure)
            sel_1_atoms = u.select_atoms(sel_1)
            sel_2_atoms = u.select_atoms(sel_2)    
            # set up analysis of native contacts ("salt bridges"); salt bridges have a distance <6 A
            #ca1 = contacts.ContactAnalysis1(u, select=(sel_1, sel_2), refgroup=(sel_1_atoms, sel_2_atoms), radius=6.0) 
            ca1 = contacts.Contacts(u, select=(sel_1, sel_2), refgroup=(sel_1_atoms, sel_2_atoms), radius=6.0)  
            # iterate through trajectory and perform analysis of "native contacts" Q  
            ca1.run() 
            # print number of averave contacts
            average_contacts = np.mean(ca1.timeseries[:, 1])
            print('average contacts = {}'.format(average_contacts)) 
            # saving native conatcts 
            np.savetxt(self.result_path + 'native_contact_%i.txt' %n_traj, ca1.timeseries[::int(self.frame_stride)]) 

        self.average_contacts = average_contacts

    def combine_native_contact(self):

        for n_traj in range(self.traj_start, self.traj_end, self.traj_stride):     
            print("stacking frame_native_contact:", n_traj);   
            fin = open(self.result_path + 'native_contact_%i.txt' %n_traj, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_native_contact_sys_%i.txt' %self.sys_id, "a");  
            fout.write(data1)
            fout.close() 

    def plot_native_contact(self):

        ## Match on calculate_native_contact()

        ca1 = np.loadtxt(self.result_path + 'stack_native_contact_sys_%i.txt' %self.sys_id)   
        fig = plt.figure(figsize=(8,4)) 
        ax = fig.add_subplot(111)
        frame = []
        for i in range(len(ca1[:, 1])): 
            frame.append(i*self.frame_stride)       
        ax.plot(frame, ca1[:, 1])
        ax.set(xlabel='frame', ylabel='fraction of native contacts',
               title='Native Contacts, average = {:.2f}'.format(self.average_contacts))
        return plt

    def calculate_distance_matrix(self, sel_1 ="name CA", sel_2 = "name CA"):

        ## Dependency on calculate_native_contact()

        len_traj = 0 

        # iterating over trajectories 
        for n_traj in range (self.traj_start, self.traj_end, self.traj_stride):   
            #u = MDAnalysis.Universe(self.data_path + self.pdb_filename, self.data_path + self.trajectory_filename + str(n_traj) + self.trajectory_extention)     
            #print("trajectory no:", n_traj, ", length of trjectory:", int(len(u.trajectory)/int(self.frame_stride)))  
            u = self.u_total[n_traj]  
            len_traj = len_traj + len(u.trajectory)  
            # distance matrix calculation over trajectory 
            sel_1_atoms = u.select_atoms(sel_1)
            sel_2_atoms = u.select_atoms(sel_2)   
            # distance matrix calculation over trajectory 
            u.trajectory[0]     
            dist_arr_0 = distances.distance_array(sel_1_atoms.positions, # reference
                                        sel_2_atoms.positions, # configuration
                                        box=u.dimensions)  
            #print(dist_arr_0[0])    
            temp = dist_arr_0[0]  
            for x in range(1, len(u.trajectory), int(self.frame_stride)):   
                u.trajectory[x]    
                dist_arr = distances.distance_array(sel_1_atoms.positions, # reference
                                                sel_2_atoms.positions, # configuration
                                                box=u.dimensions)  
                #print("******", dist_arr[0]) 
                dist_arr = np.vstack((temp, dist_arr))  
                temp = dist_arr  
            print("ditance matrix shape:", dist_arr.shape, "each distance matrix shape:", len(dist_arr_0))   
            # saving distance matrix  
            np.savetxt(self.result_path + 'dist_arr_%i.txt' %n_traj, dist_arr) 

        self.total_len_traj_distance_matrix = len_traj
        self.dist_arr_0_distance_matrix = dist_arr_0

    def combine_distance_matrix(self):

        for n_traj in range(self.traj_start, self.traj_end, self.traj_stride):    
            #print("stacking frame_distance_matrix:", n_traj);   
            fin = open(self.result_path + 'dist_arr_%i.txt' %n_traj, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_dist_arr_sys_%i.txt' %self.sys_id, "a");  
            fout.write(data1)
            fout.close() 

    def distance_matrix_hd5y(self, pathname="./results/data.h5"):

        ## Dependency on calculate_distance_matrix()

        # path for input data 
        path_data_array = self.result_path + 'stack_dist_arr_sys_%i.txt' %self.sys_id   
        frames = self.total_len_traj_distance_matrix/int(self.frame_stride) # total number of frames to be considered       
        
        # reading distance matrix fiile 
        row = len(self.dist_arr_0_distance_matrix);     
        col = self.dist_arr_0_distance_matrix.shape[1];    
        nf = int(1*frames);     
        samples = (nf);
        row_num = (nf)*row;
        column_num = (col); 
        j_count = 0;    
        k_count = 0;    
        array_f_int = np.zeros(shape=(row_num,column_num));  
        # reading  
        with open(path_data_array) as infile:
            for line in infile:    
                array_f_string = line.split();  
                array_f_array = np.array(list(array_f_string), dtype='|S4');  
                array_f_float = array_f_array.astype(np.float64);    
                array_f_int[j_count] = array_f_float;
                if j_count == k_count:  
                    print('frames read:', int((j_count/row)));
                    k_count = k_count + 10000*row;      
                j_count = j_count + 1;   
                if j_count == (row_num):
                    break;
        print('initial matrix array dimension:', np.shape(array_f_int)); 
        # saving to hd5y 
        hf = h5py.File(pathname, 'w') 
        hf.create_dataset('dataset_fspeptide', data=array_f_int)  
        hf.close() 

    def read_hd5y(self, pathname="./results/data.h5"):

        hf = h5py.File(pathname, 'r')  
        keys_list = list(hf.keys()) 
        keys_str = ' '.join([str(elem) for elem in keys_list])  
        n1 = np.array(hf[keys_str][:]) #dataset_name is same as hdf5 object name 
        print("hd5y matrix array dimension:", n1.shape)   

    def calculate_radius_gyration(self):

        len_traj = 0 
        # iiteratiing over trajectories 
        for n_traj in range (self.traj_start, self.traj_end, self.traj_stride):     
            #u = MDAnalysis.Universe(self.data_path + self.pdb_filename, self.data_path + self.trajectory_filename + str(n_traj) + self.trajectory_extention)     
            #print("trajectory no:", n_traj, ", length of trjectory:", int(len(u.trajectory)/int(self.frame_stride)))   

            u = self.u_total[n_traj] 
            len_traj = len_traj + len(u.trajectory)  
            # running r_g calculation 
            Rgyr = []  
            protein = u.select_atoms("protein") 
            for ts in u.trajectory: 
                #   Rgyr.append((u.trajectory.time, protein.radius_of_gyration())) 
                Rgyr.append((ts.frame, protein.radius_of_gyration()))  
            Rgyr = np.array(Rgyr)      
            # saving radius of gyration  
            np.savetxt(self.result_path + 'rg_%i.txt' %n_traj, Rgyr[::int(self.frame_stride)])  

    def combine_radius_gyration(self):

        for n_traj in range(self.traj_start, self.traj_end, self.traj_stride):    
            # print("stacking frame:", n_traj);   
            fin = open(self.result_path + 'rg_%i.txt' %n_traj, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_rg_sys_%i.txt' %self.sys_id, "a");  
            fout.write(data1)
            fout.close() 

    def plot_radius_gyration(self):

        # plotting rg 
        Rgyr = np.loadtxt(self.result_path + 'stack_rg_sys_%i.txt' %self.sys_id)    
        # plotting radius of gyration   
        fig = plt.figure(figsize=(16,8)) 
        ax = fig.add_subplot(111)   
        frame = []
        for i in range(len(Rgyr[:, 1])): 
            frame.append(i*self.frame_stride)   
        ax.plot(frame, Rgyr[:,1], 'r--', lw=2, label=r"$R_G$")
        ax.set_xlabel("time (frame)")
        ax.set_ylabel(r"radius of gyration $R_G$ ($\AA$)")    
        #plt.xlim(0, 500000)    
        #plt.ylim(50, 120)  
        return plt

    def calculate_sasa(self, mode='residue'):

        # joinning trajectories  
        traj_tot = md.load(self.data_path + self.trajectory_filename + self.first_index + self.trajectory_extention, top=self.data_path + self.pdb_filename)       
        for x in range (self.traj_start+1, self.traj_end, self.traj_stride): 
            traj_temp = md.load(self.data_path + self.trajectory_filename +str(x)+self.trajectory_extention, top=self.data_path + self.pdb_filename)       
            traj_tot = traj_tot.join(traj_temp, check_topology=True, discard_overlapping_frames=False) 
        # saving specific atom types trajectory 
        atoms_to_keep = [a.index for a in traj_tot.topology.atoms if a.name == 'CA']
        traj_tot.restrict_atoms(atoms_to_keep)  # this acts inplace on the trajectory
        traj_tot.save(self.result_path + 'CA_mdtraj.h5')  

        # calculating sasa 
        trajectory = md.load(self.result_path + 'CA_mdtraj.h5') 
        sasa = md.shrake_rupley(trajectory, mode=mode) 
        sasa_f = sasa[::self.frame_stride]   
        self.total_sasa = sasa_f.sum(axis=1)

    def plot_sasa(self):

        # plotting sasa 
        fig = plt.figure(figsize=(8,4)) 
        ax = fig.add_subplot(111)
        self.frame = []
        for i in range(len(self.total_sasa)): 
            self.frame.append(i*self.frame_stride)    
        ax.plot(self.frame, self.total_sasa) 
        ax.set(xlabel='time (frame)', ylabel='Total SASA (nm)^2')
        return plt
 
    # calculating autocorrelation 
    def autocorr(self,x): #"Compute an autocorrelation with numpy"
        x = x - np.mean(x)
        result = np.correlate(x, x, mode='full')
        result = result[result.size//2:]
        return result / result[0] 

    def plot_autocorrelation(self):

        # plotting autocorrelation 
        plt.semilogx(self.frame, self.autocorr(self.total_sasa))
        plt.xlabel('time (frame)', size=16)
        plt.ylabel('SASA autocorrelation', size=16)
        return plt

    def calculate_dihedral_angles(self, res_id_start=1,res_id_end=10):

        self.res_id_start = res_id_start # protein residue id  
        self.res_id_end = res_id_end # protein residue id 
        len_traj = 0 

        for n_traj in range (self.traj_start, self.traj_end, self.traj_stride):     
            #u = MDAnalysis.Universe(data_path + "fspeptide.pdb", data_path + "trajectory%i.xtc" %n_traj)     
            #print("trajectory no:", n_traj, ", length of trjectory:", int(len(u.trajectory)/int(frame_stride)))   
            u = self.u_total[n_traj]
            len_traj = len_traj + len(u.trajectory)      
            protein = u.select_atoms('protein') 
            #print('There are {} residues in the protein'.format(len(protein.residues)))  
            # phi_selection() returns an ordered AtomGroup of the atoms 
            # in the ϕ angle of a residue if they can be found, and None if not  
            for res in u.residues[1:10]: 
                phi = res.phi_selection()
                if phi is None:
                    names = None
                else:
                    names = phi.names
            #print('{}: {} '.format(res.resname, names))    
            # converting it to a Dihedral object 
            angle = [res.phi_selection() for res in protein.residues[self.res_id_start:self.res_id_end]] 
            angle[0].dihedral.value() 
            # similar functions exist for the other angles 
            #Φ angle (Residue.phi_selection)   
            #ψ angle (Residue.psi_selection)
            #ω angle (Residue.omega_selection) 
            #χ1 angle (Residue.chi1_selection)   
            # iterating over trajectory 
            self.dihs = dihedrals.Dihedral(angle).run();  
            # saving dihedral   
            np.savetxt(self.result_path + 'dihs_%i.txt' %n_traj, self.dihs.angles[::self.frame_stride])  

    def combine_dihedral_angles(self):

        # combining individual dihs files  
        for n_traj in range(self.traj_start, self.traj_end, self.traj_stride):    
            #print("stacking frame:", n_traj);   
            fin = open(self.result_path + 'dihs_%i.txt' %n_traj, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_dihs_sys_%i.txt' %self.sys_id, "a");  
            fout.write(data1)
            fout.close() 

    def plot_dihedral_angles(self):


        # plotting 
        self.dihs.angles = np.loadtxt(self.result_path + 'stack_dihs_sys_%i.txt' %self.sys_id)     
        labels = ['Res {}'.format(n) for n in np.arange(self.res_id_start, self.res_id_end)]  
        for ang, label in zip(self.dihs.angles.T, labels):
            plt.plot(ang, label=label)
        plt.xlabel('Frame')
        plt.ylabel('Angle (degrees)')
        plt.legend()   
        return plt  

    def combine_all(self, sys_start = 3, sys_end=4, sys_stride=1):

        # creating stack of all lables 
        stack_frame = np.loadtxt(self.result_path + 'stack_frame_sys_%i.txt' %self.sys_id)      
        stack_rmsd = np.loadtxt(self.result_path + 'stack_rmsd_sys_%i.txt' %self.sys_id)  
        stack_rg = np.loadtxt(self.result_path + 'stack_rg_sys_%i.txt' %self.sys_id)   
        stack_native_contact = np.loadtxt(self.result_path + 'stack_native_contact_sys_%i.txt' %self.sys_id)     
        all_label = np.hstack((stack_frame, stack_rmsd[:,[2]], stack_rg[:,[1]], stack_native_contact[:,[1]]))   
        # saving label together 
        # 1: frame 2: system 3: rmsd 4: rg 5: native contact 
        np.savetxt(self.result_path + 'all_label_sys_%i.txt' %self.sys_id, all_label)  


        for n_sys in range(sys_start, sys_end, sys_stride):    
            fin = open(self.result_path + 'stack_dist_arr_sys_%i.txt' %n_sys, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_dist_arr_sys_all.txt', "a");  
            fout.write(data1)
            fout.close()  

        for n_sys in range(sys_start, sys_end, sys_stride):    
            fin = open(self.result_path + 'stack_native_contact_sys_%i.txt' %n_sys, "r"); 
            data1 = fin.read()  
            fin.close()
            fout = open(self.result_path + 'stack_native_contact_sys_all.txt', "a");  
            fout.write(data1)
            fout.close()  

    def convert_hd5y( self, row=21, col=21,frames=1800, pathname='./results/stack_dist_arr_sys_all.txt'):
        # reading distance matrix fiile 
        nf = int(1*frames);     
        samples = (nf);
        row_num = (nf)*row;
        column_num = (col); 
        j_count = 0;    
        k_count = 0;    
        array_f_int = np.zeros(shape=(row_num,column_num));  
        # reading  
        with open(pathname) as infile:
            for line in infile:    
                array_f_string = line.split();  
                array_f_array = np.array(list(array_f_string), dtype='|S4');  
                array_f_float = array_f_array.astype(np.float);    
                array_f_int[j_count] = array_f_float;
                if j_count == k_count:  
                    print('frames read:', int((j_count/row)));
                    k_count = k_count + 10000*row;      
                j_count = j_count + 1;   
                if j_count == (row_num):
                    break;
        print('initial matrix array dimension:', np.shape(array_f_int)); 
        # saving to hd5y 
        hf = h5py.File(self.result_path + 'data_sys_all.h5', 'w') 
        hf.create_dataset('dataset_demo_sys_all', data=array_f_int)  
        hf.close()    



if __name__ == "__main__":

    pp = Preprocessing(data_path = "./data/", result_path= "./results/",traj_start = 1, traj_end = 7, traj_stride = 1 ,frame_stride = 10, sys_id = 3, 
          pdb_filename = "fspeptide.pdb", trajectory_filename = "trajectory", trajectory_extention = ".xtc", first_index ="1")

    # pp.calculate_rmsd()
    # pp.combined_rmsd()
    # pp.combined_frame()
    # plt1=pp.plot_rmsd()
    # plt1.savefig('rmsd.png')

    #pp.calculate_native_contact()
    #pp.combine_native_contact()
    #plt2=pp.plot_native_contact()
    #plt2.savefig('native.png')


    ###pp.calculate_distance_matrix(self, sel_1 ="name CA", sel_2 = "name CA")

    #pp.calculate_distance_matrix()
    #pp.combine_distance_matrix()

    #### pathname = "./results/data.h5"

    #pp.distance_matrix_hd5y()
    #pp.read_hd5y()

    #pp.calculate_radius_gyration()
    #pp.combine_radius_gyration()
    #plt3=pp.plot_radius_gyration()
    #plt3.savefig('gyration.png')

    #pp.calculate_sasa()
    #plt4=pp.plot_sasa()
    #plt4.savefig('sasa.png')
    #plt5=pp.plot_autocorrelation()
    #plt5.savefig('sasa_cor.png')

    ####pp.calculate_dihedral_angles(res_id_start=1,res_id_end=10)

    #pp.calculate_dihedral_angles()
    #pp.combine_dihedral_angles()
    #plt6 = pp.plot_dihedral_angles()
    #plt6.savefig('dihedral.png')

    pp.combine_all()
    pp.convert_hd5y()

    


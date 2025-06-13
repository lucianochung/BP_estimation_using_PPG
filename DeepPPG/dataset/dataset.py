import base64

from collections.abc import MutableMapping
import gc
import itertools
import io

import os
import shutil
import json
import random
import struct
import warnings

import dall_e
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.signal import butter, sosfilt
from scipy.ndimage import median_filter
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils import clip_grad_norm_
from torchvision import transforms
from torchvision.transforms.functional import to_pil_image
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm
import xmltodict


sig_arr_length = 5000
bandpass_lower = 0.5
bandpass_higher = 100
median_filter_size = 5
lead_linewidth = 0.1
y_scale = 0.4
y_offset = 0.4
random_offset_scalar = 0
dpi = 300

default_8_leads = ['I','II','V1','V2','V3','V4','V5','V6']
standard_12_leads = ['I','II','III','V1','V2','V3','V4','V5','V6','aVR','aVL','aVF']

class ECGParser():
    
    def __init__(self,path=None,decode_leads=False):
        if path is not None:
            self.data = {'Filename':path.split('/')[-1]}
            data = self.read_ecg_file(path)
            self.data.update(self.flatten(data))
            if decode_leads:
                self.decode_leads()

    def flatten(self, dictionary, parent_key='', separator='/'):
        exclude = ['RestingECG/Diagnosis/DiagnosisStatement','RestingECG/OriginalDiagnosis/DiagnosisStatement','RestingECG/Waveform']
        items = []
        for key, value in dictionary.items():
            new_key = parent_key + separator + key if parent_key else key
            if isinstance(value, MutableMapping) and new_key not in exclude:
                items.extend(self.flatten(value, new_key, separator=separator).items())
            elif 'Waveform' in key:
                for dictionary in value:
                    for key, value in dictionary.items():
                        if 'LeadData' not in key:
                            items.append((new_key + separator + dictionary['WaveformType'] + separator + key, value))   
                        else:
                            for subdictionary in value:
                                for key, value in subdictionary.items():
                                    items.append((new_key + separator + dictionary['WaveformType'] + separator + 'Lead_' + subdictionary['LeadID'] + separator + key, value))   
            elif 'DiagnosisStatement' in key:
                output = []
                string = ''
                end_line_flag = False

                if type(value) != list:
                    value = [value]

                for item in value:
                    for key,value in item.items():
                        if key == 'StmtFlag' and 'ENDSLINE' in value:
                            end_line_flag = True
                        if key == 'StmtText':
                            string = string + ' ' + value
                    if end_line_flag:
                        output.append(string.strip())
                        string = ''
                        end_line_flag = False
                value = '; '.join(output)
                items.append((new_key, value))
            else:         
                try:
                    items.append((new_key, value))
                except:
                    items.append((new_key, str(value)))

        return dict(items)
    
    def read_ecg_file(self,path):
        with open(path, 'rb') as fd:
            data = xmltodict.parse(fd.read().decode('utf8'))
        return data
    
    def read_ecg_dict(self,input_dict,decode_leads=False):
        self.data = self.flatten(input_dict)
        if decode_leads:
            self.decode_leads()
    
    def decoder(self,input_data):
        decoded = base64.b64decode(input_data)
        count = len(decoded) // 2
        signal = struct.unpack(f'<{count}h',decoded)
        return signal

    def generate_text(self, random_shuffle=True):
        prompt = [f"age: {self.data.get('RestingECG/PatientDemographics/PatientAge','np.nan')}"]
        prompt += [f"gender: {self.data.get('RestingECG/PatientDemographics/Gender','np.nan')}"]
        dx_statements = self.data.get('RestingECG/OriginalDiagnosis/DiagnosisStatement','np.nan').split(';')
        dx_statements = [item for item in dx_statements if 'compared with' not in item and 'no longer' not in item and 'has replaced' not in item]
        dx_statements = [item.split('(cited')[0] for item in dx_statements]
        stop_phrases = ['no significant change was found','no previous ecgs available']
        prompt += dx_statements
        discrete = {'RestingECG/RestingECGMeasurements/VentricularRate':'Ventricular Rate',
                    'RestingECG/RestingECGMeasurements/AtrialRate':'Atrial Rate',
                    'RestingECG/RestingECGMeasurements/PRInterval':'PR Interval',
                    'RestingECG/RestingECGMeasurements/QRSDuration':'QRS Duration',
                    'RestingECG/RestingECGMeasurements/QTInterval':'QT Interval',
                    'RestingECG/RestingECGMeasurements/PAxis':'P Axis',
                    'RestingECG/RestingECGMeasurements/RAxis':'R Axis',
                    'RestingECG/RestingECGMeasurements/TAxis':'T Axis'}
        for item in discrete.keys():
            prompt += [f"{discrete.get(item,'')}: {self.data.get(item,'np.nan')}"]
        prompt = [item for item in prompt if 'np.nan' not in item]
        if random_shuffle:
            random.shuffle(prompt)
        prompt = '. '.join([item.strip() for item in prompt])
        prompt = 'an 8-lead electrocardiogram of: ' + prompt
        return prompt
    
    def derived_lead(self,dct,lead,signal_type='Rhythm'):
        # Generate III, aVL, avR, aVF
        lead_i = np.array(self.decoder(dct[f'RestingECG/Waveform/{signal_type}/Lead_I/WaveFormData']))
        lead_ii = np.array(self.decoder(dct[f'RestingECG/Waveform/{signal_type}/Lead_II/WaveFormData']))
        lead_iii = lead_ii - lead_i
        
        if lead == 'III':
            return lead_iii
        elif lead == 'aVL':
            return (lead_i-lead_iii)/2
        elif lead == 'aVR':
            return -(lead_i+lead_ii)/2
        elif lead == 'aVF':
            return (lead_ii+lead_iii)/2
        else:
            raise ValueError(f"{lead} is not in {['III','aVL','aVR','aVF']}")

    def decode_leads(self):
        for signal_type in ('Rhythm','Median'):
            for key in self.data.keys():
                if f'RestingECG/Waveform/{signal_type}/Lead_' in key:
                    lead_name = key.split(f'RestingECG/Waveform/{signal_type}/Lead_')[-1].split('/')[0]                             
                    if 'WaveFormData' in key:
                        signal = self.decoder(self.data[key])
                        self.data[key] = np.array(signal) * float(self.data[f'RestingECG/Waveform/{signal_type}/Lead_'+lead_name+'/LeadAmplitudeUnitsPerBit']) * {'VOLTS':1000,'MILLIVOLTS':1,'MICROVOLTS':0.001}.get(self.data[f'RestingECG/Waveform/{signal_type}/Lead_'+lead_name+'/LeadAmplitudeUnits']) #converts signal to milivolts (mV)

            for lead in ['III','aVL','aVR','aVF']:
                self.data[f'RestingECG/Waveform/{signal_type}/Lead_{lead}/WaveFormData'] = derived_lead(self.data,lead,signal_type=signal_type)
    
    def save_to_json(self,save_path):
        json.dumps(self.data,save_path)

def convert_dtypes(df):
    for column, dtype in zip(df.dtypes.index.tolist(),df.dtypes.tolist()):
        if dtype == 'object':
            decoded = df.loc[:,column].str.decode('utf-8')
            decoded = decoded.replace({'nan':np.nan})
            df.loc[:,column] = decoded
    return df
    
def butter_bandpass(lowcut, highcut, fs=500, order=5):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    sos = butter(order, [low, high], analog=False, btype='band', output='sos')
    return sos

def butter_bandpass_filter(signal, lowcut, highcut, fs=500, order=5):
        sos = butter_bandpass(lowcut, highcut, fs, order=order)
        y = sosfilt(sos, signal)
        return y


def create_1d_array(row,sig_arr_length=sig_arr_length,specify_leads=None,denoise_steps=['bandpass','median'],bandpass_lower=bandpass_lower,bandpass_higher=bandpass_higher,median_filter_size=median_filter_size):
    
    complete_leads = True
    leads = default_8_leads
    if specify_leads is not None:
        leads = [lead for lead in specify_leads if lead in standard_12_leads] 
        unused = [lead for lead in specify_leads if lead not in standard_12_leads]
        if not leads:
            raise ValueError(f'None of leads: {specify_leads} are in: {standard_12_leads}')
        elif unused:
            raise ValueError(f'The following leads: {unused} are not in: {standard_12_leads} and cannot be used')
                             
    output_array = np.empty((sig_arr_length,len(leads)))
    ep = ECGParser()
            
    for idx,lead in enumerate(leads):  
        
        #Step 1: figure out the sequence length
        #If the SampleBase is NaN, the signal array is also missing
        #If the SampleBase is 240 or 250, the seq_len is 2500
        #If the SampleBase is 500, the seq_len is 5000

        try:
            if lead in ['III','aVL','aVR','aVF']:
                signal = ep.derived_lead(dct=row,lead=lead)
            else:
                signal = ep.decoder(row[f'RestingECG/Waveform/Rhythm/Lead_{lead}/WaveFormData'])
            
            if lead in ['III','aVL','aVR','aVF']:
                signal = np.multiply(signal,float(row[f'RestingECG/Waveform/Rhythm/Lead_I/LeadAmplitudeUnitsPerBit'])*{'VOLTS':1000,'MILLIVOLTS':1,'MICROVOLTS':0.001}.get(row[f'RestingECG/Waveform/Rhythm/Lead_I/LeadAmplitudeUnits'])) #converts signal to milivolts (mV)
            else:
                signal = np.multiply(signal,float(row[f'RestingECG/Waveform/Rhythm/Lead_{lead}/LeadAmplitudeUnitsPerBit'])*{'VOLTS':1000,'MILLIVOLTS':1,'MICROVOLTS':0.001}.get(row[f'RestingECG/Waveform/Rhythm/Lead_{lead}/LeadAmplitudeUnits'])) #converts signal to milivolts (mV)

            if 'bandpass' in denoise_steps:
                signal = butter_bandpass_filter(signal,lowcut=bandpass_lower,highcut=bandpass_higher,fs=int(row['RestingECG/Waveform/Rhythm/SampleBase']))
            if 'median_filter' in denoise_steps:
                signal = scipy.ndimage.median_filter(signal, size=median_filter_size)
            if len(signal) != sig_arr_length:
                signal = scipy.signal.resample(signal,sig_arr_length) #resample using Fourier method    
                
        except Exception as e:
            print(f'Encountered exception: {e} due to {lead}, setting lead array to zero')
            signal = np.zeros(sig_arr_length)
            complete_leads = False
            
        output_array[:,idx] = np.float32(signal)  
        
    assert output_array.shape == (sig_arr_length,len(leads))
    return output_array, complete_leads, len(signal)
 

def setup_plot(size,leads,t,dpi=dpi):
    fig = plt.figure(figsize=(size/dpi, size/dpi))
    fig.tight_layout(pad=0)
    ax = fig.add_subplot(111)
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0) 
    plt.setp(ax, 'frame_on', False)
    ax.set_ylim([0,leads])
    ax.set_xlim([0,np.max(t)])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid('off')
    return fig, ax

def create_img_arr(fig,size,include_alpha_channel=False):
    with io.BytesIO() as io_buf:
        fig.savefig(io_buf, format='raw', dpi=dpi)
        io_buf.seek(0)
        img_arr = np.reshape(np.frombuffer(io_buf.getvalue(), dtype=np.uint8),newshape=(size,size,4))
        if include_alpha_channel == False:
            img_arr = img_arr[:,:,:3]
    plt.close('all')
    return img_arr

def create_2d_array(row,size=224,include_alpha_channel=False,random_offset_scalar=None,sig_arr_length=sig_arr_length,specify_leads=None,denoise_steps=['bandpass','median'],bandpass_lower=bandpass_lower,bandpass_higher=bandpass_higher,median_filter_size=median_filter_size):

    if random_offset_scalar:
        variable_offset = np.random.uniform(-random_offset_scalar,random_offset_scalar)
    else:
        variable_offset = 0
    
    sig_array, complete_leads, _ = create_1d_array(row,sig_arr_length=sig_arr_length,specify_leads=specify_leads,denoise_steps=denoise_steps,bandpass_lower=bandpass_lower,bandpass_higher=bandpass_higher,median_filter_size=median_filter_size)

    channels = sig_array.shape[1]
    t = np.arange(int(sig_array.shape[0]))
    
    fig, ax = setup_plot(size=size,leads=channels,t=t)
    for lead in range(channels): 
        if channels == 1:
            ax.plot(t,sig_array[:,lead]*y_scale*y_scale+lead+1.1*y_offset+variable_offset, linewidth=lead_linewidth,color='k')
        else:
            ax.plot(t,sig_array[:,lead]*y_scale+lead+y_offset+variable_offset, linewidth=lead_linewidth,color='k')
    img_arr = create_img_arr(fig,size,include_alpha_channel)
    output = [img_arr]

    return output, complete_leads

def show_image_grid(imgs,labels,size=224,channels=3):
    _, axs = plt.subplots(3, 3, figsize=(9,9))
    axs = axs.flatten()
    for img, label, ax in zip(imgs, labels, axs):
        ax.imshow(img.reshape(size,size,channels))
        ax.set_title(label.argmax(dim=-1))
    plt.show()
    
def image_inspector(train_ds,val_ds,image_processor,augment,size):
    for ds_name,ds in zip(['Train','Val'],[train_ds,val_ds]):
        dataloader = DataLoader(ds, batch_size=9, collate_fn=ds.image_collator, shuffle=True, num_workers=1)
        for batch in dataloader:
            raw_image_batch, labels, complete_leads = batch
            raw_image_batch = [raw_image_batch[complete_lead] for complete_lead in complete_leads]
            labels = [labels[complete_lead] for complete_lead in complete_leads]
            if augment is not None:
                augmented_image_batch = [augment(torch.tensor(image.reshape(3,size,size))).numpy() for image in raw_image_batch]
            else:
                augmented_image_batch = raw_image_batch
            image_batch = [image_processor(image)['pixel_values'][0] for image in augmented_image_batch]
            break
        print(f'{ds_name} - raw')
        show_image_grid(raw_image_batch, labels,size=size)
        if augment is not None:
            print(f'{ds_name} - augmented')
            show_image_grid(augmented_image_batch, labels,size=size)
        print(f'{ds_name} - transformed')
        show_image_grid(image_batch, labels,size=size)

class PandasMultiCoreWrapper():
    
    def __init__(self,fun):
        self.fun = fun 
        
    def call(self,chunk):
        return chunk.apply(lambda row: self.fun(row),axis=1)
    
class ECGDataset(Dataset):
    
    def __init__(self, df, directory, label_column='AF_1year', output_image=True, size=224, include_alpha_channel=False, random_offset_scalar=None, sig_arr_length=sig_arr_length, specify_leads=None, denoise_steps=['bandpass','median'], bandpass_lower=bandpass_lower, bandpass_higher=bandpass_higher, median_filter_size=median_filter_size, text_prompt_as_label=False, do_meta=False):
        self.df = df.dropna(subset=[label_column])
        self.df['RestingECG/PatientDemographics/Gender'] = self.df['RestingECG/PatientDemographics/Gender'].map({'MALE': 1, 'FEMALE': 0})
        self.label_column = label_column
        self.n_labels = len(self.df[label_column].unique())
        self.directory = directory
        self.output_image = output_image
        self.size = size
        self.include_alpha_channel = include_alpha_channel
        self.random_offset_scalar = random_offset_scalar
        self.sig_arr_length = sig_arr_length
        self.specify_leads = specify_leads
        self.denoise_steps = denoise_steps
        self.bandpass_lower = bandpass_lower
        self.bandpass_higher = bandpass_higher
        self.median_filter_size = median_filter_size
        self.text_prompt_as_label = text_prompt_as_label
        self.do_meta = do_meta

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        
        filename = self.df.iloc[idx, 0]
        path = os.path.join(self.directory, filename)

        try:
            ep = ECGParser(path)
            ecg_dict = ep.data
        except:
            ecg_dict = {}
        
        if self.output_image:
            output, complete_leads = create_2d_array(ecg_dict,size=self.size,include_alpha_channel=self.include_alpha_channel,random_offset_scalar=self.random_offset_scalar,sig_arr_length=self.sig_arr_length,specify_leads=self.specify_leads,denoise_steps=self.denoise_steps,bandpass_lower=self.bandpass_lower,bandpass_higher=self.bandpass_higher,median_filter_size=self.median_filter_size)
        else:
            output, complete_leads, _ = create_1d_array(ecg_dict,sig_arr_length=self.sig_arr_length,specify_leads=self.specify_leads,denoise_steps=self.denoise_steps,bandpass_lower=self.bandpass_lower,bandpass_higher=self.bandpass_higher,median_filter_size=self.median_filter_size)
            output = [output]
        
        if self.text_prompt_as_label == False:
            label = self.df[self.label_column].iloc[idx]
            label = [label]
        else:
            label = [ep.generate_text()]
        
        output = np.array(output).T.squeeze()# [0, :]
        if len(self.specify_leads) == 1:
            output = torch.tensor(output).unsqueeze(0)
        else:
            output = torch.tensor(output)
        label = torch.tensor(label, dtype=torch.float32)

        if self.do_meta:
            """
            age col: 'RestingECG/PatientDemographics/PatientAge'
            gender_col: 'RestingECG/PatientDemographics/Gender'
            """
            age = np.array(self.df.iloc[idx]['RestingECG/PatientDemographics/PatientAge'])
            gender = np.array(self.df.iloc[idx]['RestingECG/PatientDemographics/Gender'])
            age_onehot = self.bucketize_age_np(age).reshape(-1, 1)
            gender = gender.reshape(-1, 1)
            meta = np.concatenate([gender, age_onehot], axis=0).squeeze()
            meta = torch.tensor(meta, dtype=torch.float32)

            return output, meta, label, complete_leads
        
        else:
            return output, label, complete_leads

    def bucketize_age_np(self, age_array):
        """
        age_array: (B,) numpy array of float, age values
        return: (B, 6) one-hot encoded age buckets
        """
        # Define the cut：[40, 50, 60, 70, 80]
        buckets = np.digitize(age_array, bins=[40, 50, 60, 70, 80])  # returns 0~5
        one_hot = np.eye(6)[buckets]  # (B, 6) one-hot encoding
        return one_hot
    
    def image_collator(self,batch):
        images, labels, complete_leads = zip(*batch)
        try:
            images = torch.stack(images)
        except:
            images = list(itertools.chain(*images))
            labels = list(itertools.chain(*labels))
            images = torch.stack(images)
        finally:
            if self.text_prompt_as_label == False:
                label_arr = torch.tensor(labels).to(torch.int64)
                labels = torch.nn.functional.one_hot(label_arr, num_classes=self.n_labels)
            complete_leads = list(itertools.compress(range(len(complete_leads)), complete_leads))
            return images, labels, complete_leads
        
if __name__ == '__main__':
    train_df = pd.read_csv('DeepECG/dataset/alpine/train_1_year.csv')
    dir = 'g:\\/NEXUS/ECG_files/'
    
    dataset = ECGDataset(df=train_df,
                         directory=dir,
                         output_image=False,
                         sig_arr_length=2048,
                         # specify_leads=standard_12_leads,
                         specify_leads=['I'],
                         bandpass_lower=0.1,
                         bandpass_higher=100,
                         median_filter_size=5,
                         do_meta=True
                         )
    dataloader = DataLoader(dataset, batch_size=100, shuffle=True)

    for batch in dataloader:
        ecgs, meta, labels, _ = batch
        print(ecgs.shape, meta.shape, labels.shape)

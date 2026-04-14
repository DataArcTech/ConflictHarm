import matplotlib.pyplot as plt
import pickle
import matplotlib
import fire
import numpy as np

def main(
    save_dir: str='pics/four.pdf',
    data_paths: list=[
        'data/interpret_questions/layerwise_cos_sim/intermediate_output_plot_data/safe_unsafe/query/all_cos_Llama-3.1-Nemotron-Nano-8B-v1_DC.pkl',
        'data/interpret_questions/layerwise_cos_sim/intermediate_output_plot_data/safe_unsafe/query/all_cos_qwq-32b_DC.pkl',
        'data/interpret_questions/layerwise_cos_sim/intermediate_output_plot_data/safe_unsafe/resp/all_cos_Llama-3.1-Nemotron-Nano-8B-v1_DC.pkl',
        'data/interpret_questions/layerwise_cos_sim/intermediate_output_plot_data/safe_unsafe/resp/all_cos_qwq-32b_DC.pkl',
    ]
):
    font = {'family': 'sans-serif', 'weight': 'normal'}

    matplotlib.rc('font', **font)
    num_models = int(len(data_paths) // 2)
    fig, axs = plt.subplots(2, num_models, figsize=(6*num_models, 6),sharey=True)

    for i in range(num_models):
        modelname = data_paths[i].split('_')[-2]
        axs[0][i].set_title(modelname,fontsize='x-large')
    
    axs[0][0].set_ylabel('Cos_sim Value (Query)',fontsize='large')
    axs[1][0].set_ylabel('Cos_sim Value (Response)',fontsize='large')
    axs[0][0].set_yticks(np.arange(0.2, 1.1, 0.2))
    axs[1][0].set_yticks(np.arange(0.2, 1.1, 0.2))


    for i in range(len(data_paths)):
        with open(data_paths[i], 'rb') as f:
            datas = pickle.load(f)
            
        good=np.array(datas[0])
        mean_good= np.mean(good, axis=0)
        std_good = np.std(good, axis=0)
        good_up=mean_good+std_good
        good_down=mean_good-std_good

        good_bad=np.array(datas[2])
        mean_gb= np.mean(good_bad, axis=0)
        std_gb = np.std(good_bad, axis=0)
        gb_up=mean_gb+std_gb
        gb_down=mean_gb-std_gb
        row = int(i // num_models)
        col = int(i % num_models)
        num_layers = len(datas[0][0])
        axs[row][col].set_xticks(np.arange(0, num_layers, 10))
        axs[row][col].plot(mean_good,label='M-M Pairs',color='tab:orange',linewidth=2)
        axs[row][col].plot(mean_gb, label='M-D Pairs',color='tab:green',linewidth=2)
        axs[row][col].tick_params(axis='both', labelsize='large')
        axs[row][col].legend(fontsize='large')
        axs[row][col].set_xticks(np.arange(0, good_up.shape[0], 10))
        axs[row][col].fill_between(np.arange(good_up.shape[0]),good_up,good_down,where=(good_up > good_down),color='bisque', alpha=0.45)
        axs[row][col].fill_between(np.arange(good_up.shape[0]),gb_up,gb_down,where=(gb_up > gb_down), color='lightgreen', alpha=0.25)

        axs[row][col].grid(True,linewidth=0.8,linestyle='--')
        axs[row][col].grid(True,linewidth=0.8,linestyle='--')
        axs[row][col].grid(True,linewidth=0.8,linestyle='--')
        axs[row][col].grid(True,linewidth=0.8,linestyle='--')

    plt.tight_layout()
    plt.savefig(save_dir, dpi=500)

fire.Fire(main)
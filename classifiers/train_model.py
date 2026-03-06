# from sklearnex import patch_sklearn 
# patch_sklearn()
import subprocess
import os
import numpy as np
import networkx as nx
import pandas as pd
import karateclub as kc
from joblib import dump
import matplotlib.pyplot as plt
import pickle
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, fbeta_score, ConfusionMatrixDisplay

from mlxtend.feature_selection import SequentialFeatureSelector as SFS
from mlxtend.plotting import plot_sequential_feature_selection as plot_sfs

subdirectories = [name for name in os.listdir('classes')]

tww_dir_list = []
for dir in subdirectories:
    tww_dir_list.append(sorted(os.listdir('classes/' + dir + '/data/train/tww')))

dir = zip(subdirectories, tww_dir_list)

graphs = []
tww = []

print("gathering (all of) the data")

for type, directory in dir:
    for file in directory:
        with open(os.path.join('classes/' + type + '/data/train/tww', file), 'r') as f:
            graph_tww = f.readline().strip('\n')

            if graph_tww == 'The graph was not completely contracted.' or graph_tww == '' or graph_tww == '1' or graph_tww == '6' or graph_tww == '11':
                continue
            
            j = 1
            while True:
                try:
                    with open(os.path.join('classes/' + type + '/data/train/graphs', file[:-3] + '_' + str(j)) + '.gr', 'r') as f:
                        G = nx.Graph()

                        first_line = f.readline().strip('\n').split(' ')
                        for i in range(int(first_line[2])):
                            G.add_node(i)
                        for line in f:
                            line = line.strip('\n').split(' ')
                            if line[2] == 'r':
                                G.add_edge(int(line[0]) - 1, int(line[1]) - 1, capacity=1, colour='r')
                            else:
                                G.add_edge(int(line[0]) - 1, int(line[1]) - 1, capacity=1, colour='b')
                        
                        graphs.append(G)
                except FileNotFoundError:
                    break
                
                tww.append(graph_tww)
                
                j = j + 1

print("We have ",len(graphs), "graphs")

#Mini example!
#print("Cutting down data for test run")
#graphs = graphs[:5]

def embed(graphs, tww, model):
    y = np.array(tww)

    X_train, X_test, y_train, y_test = train_test_split(graphs, y, test_size=0.2, stratify=y, random_state=91)

    model.fit(X_train)

    X_train = model.get_embedding()
    X_test = model.infer(X_test)

    return X_train, X_test, y_train, y_test

def rf(X_train, X_test, y_train, y_test, fi):
    print('Random Forest')
    
    #Preprocessing pipeline
    pipe = Pipeline(steps=[
        ('sca', StandardScaler()),
        ('rfc', RandomForestClassifier())
    ])
    
    param_grid = {'rfc__n_estimators': [50, 100, 200], 
                'rfc__max_depth': [None, 5, 10, 20],
                'rfc__min_samples_split': [2, 5, 10],
                'rfc__max_features': ['sqrt', 'log2']
    }

    grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_rf = grid_search.best_estimator_

    y_pred = best_rf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print('Accuracy: {}'.format(acc))

    f1 = fbeta_score(y_test, y_pred, average='macro', beta=1)
    print('F1: {}'.format(f1))

    if fi:
        print('Feature Importance')
        test = RandomForestClassifier(n_estimators=best_params.get('rfc__n_estimators'), 
                                            max_depth=best_params.get('rfc__max_depth'), 
                                            min_samples_split=best_params.get('rfc__min_samples_split'), 
                                            max_features=best_params.get('rfc__max_features'))
        test.fit(X_train, y_train)
        print(test.feature_names_in_)
        print(test.feature_importances_)

    # ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp.figure_.suptitle("Random Forest Confusion Matrix")
    plt.savefig('modelling_plots/confusion_matrix_rf.png', bbox_inches='tight')
    plt.close()

    return best_rf

def svc(X_train, X_test, y_train, y_test):
    print('SVC')

    #Preprocessing pipeline
    pipe = Pipeline(steps=[
        ('sca', StandardScaler()),
        ('svc', SVC())
    ])

    param_grid = {'svc__kernel': ['linear', 'rbf', 'sigmoid'],
                'svc__C': [0.1, 1, 10, 100],
                'svc__degree': [0, 1, 2, 3]
    }

    grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_svc = grid_search.best_estimator_

    y_pred = best_svc.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print('Accuracy: {}'.format(acc))

    f1 = fbeta_score(y_test, y_pred, average='macro', beta=1)
    print('F1: {}'.format(f1))

    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp.figure_.suptitle("SVC Confusion Matrix")
    plt.savefig('modelling_plots/confusion_matrix_svc.png', bbox_inches='tight')
    plt.close()

    return best_svc

def mlp(X_train, X_test, y_train, y_test):
    print('MLP')

    #Preprocessing pipeline
    pipe = Pipeline(steps=[
        ('sca', StandardScaler()),
        ('mlp', MLPClassifier(max_iter=16000))
    ])
    
    param_grid = {'mlp__hidden_layer_sizes': [(25,), (25, 25)],
                'mlp__activation': ['tanh', 'relu'],
                'mlp__solver': ['lbfgs', 'sgd', 'adam'],
                'mlp__alpha': [0.0001, 0.001, 0.01],
                'mlp__learning_rate': ['constant', 'adaptive']
    }
    
    #f1_micro
    grid_search = GridSearchCV(pipe, param_grid, cv=5, scoring='f1_macro', n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_params = grid_search.best_params_
    best_mlp = grid_search.best_estimator_

    y_pred = best_mlp.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print('Accuracy: {}'.format(acc))

    f1 = fbeta_score(y_test, y_pred, average='macro', beta=1)
    print('F1: {}'.format(f1))

    # ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp = ConfusionMatrixDisplay.from_predictions(y_test, best_mlp.predict(X_test))
    disp.figure_.suptitle("MLP Confusion Matrix")
    plt.savefig('modelling_plots/confusion_matrix_mlp.png', bbox_inches='tight')
    plt.close()

    return best_mlp

subprocess.run(['python', 'train_extract_feature.py'])

if not os.path.exists('models'):
    os.makedirs('models')

if not os.path.exists('embeddings'):
    os.makedirs('embeddings')

if not os.path.exists('modelling_plots'):
    os.makedirs('modelling_plots')

with open("X.pkl", "rb") as f:
    X = pickle.load(f)
os.remove("X.pkl")

y = np.array(tww)

corr_matrix = X.corr().abs()
corr_plot = sns.heatmap(corr_matrix.fillna(-0.5), cmap="rocket")
corr_plot.set_xticklabels(corr_plot.get_xticklabels(), rotation=45, horizontalalignment='right')

threshold = 0.95

diameter_avg_shortest_path_len_corr = corr_matrix.loc['diameter', 'avg_shortest_path_len']

# If the correlation exceeds the threshold, drop "diameter"
if diameter_avg_shortest_path_len_corr > threshold:
    X = X.drop(columns=['diameter'])

corr_matrix = X.corr().abs()

upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(np.bool_))
to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
X = X.drop(columns=to_drop)

print("Splitting train/test data and plotting I gain")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=91, stratify=y)

i_scores = mutual_info_classif(X_train, y_train)

features_info_gain = pd.DataFrame(i_scores, index = X_train.columns, columns =['I-Gain'])
features_info_gain.sort_values(by=['I-Gain'], ascending=True, inplace=True)


plt.barh(features_info_gain.index, features_info_gain['I-Gain'])
plt.xlabel('I-Gain')
plt.ylabel('Feature')

#plt.show()
plt.title("I-Gain plot")
plt.savefig('modelling_plots/IG.png', bbox_inches='tight')
plt.close()

def get_discriminating_features(model, X_train, y_train):
    sbs_backward = SFS(model, 
                  k_features="best", 
                  forward=False, 
                  floating=True,
                  scoring="f1_macro",
                  cv=5,
                  n_jobs=-1)

    sbs_backward.fit(X_train, y_train)

    fig1 = plot_sfs(sbs_backward.get_metric_dict(), ylabel='f1')
        
    plt.grid()
    #plt.show()
    plt.title(f"Sequential Feature Selection for {model.__class__.__name__}")
    plt.savefig(f'modelling_plots/sfs_{model.__class__.__name__.lower()}_plot.png', bbox_inches='tight')
    plt.close()
    print(sbs_backward.k_feature_names_)
    return sbs_backward.k_feature_names_

print("Getting features and training rf")
rf_features = list(get_discriminating_features(RandomForestClassifier(), X_train, y_train))
dump(rf_features, 'models/disc_rf_features.joblib')
X_rf = X[rf_features]

X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X_rf, y, test_size=0.2, random_state=91, stratify=y)
model = rf(X_train_rf, X_test_rf, y_train_rf, y_test_rf, False)
dump(model, 'models/feature_rf.joblib')

print("Getting features and training svc")
svc_features = list(get_discriminating_features(SVC(), X_train, y_train))
dump(svc_features, 'models/disc_svc_features.joblib')
X_svc = X[svc_features]

X_train_svc, X_test_svc, y_train_svc, y_test_svc = train_test_split(X_svc, y, test_size=0.2, random_state=91, stratify=y)
model = svc(X_train_svc, X_test_svc, y_train_svc, y_test_svc)
dump(model, 'models/feature_svc.joblib')

print("Getting features and training mlp")
mlp_features = list(get_discriminating_features(MLPClassifier(max_iter=8000), X_train, y_train))
dump(mlp_features, 'models/disc_mlp_features.joblib')
X_mlp = X[mlp_features]

X_train_mlp, X_test_mlp, y_train_mlp, y_test_mlp = train_test_split(X_mlp, y, test_size=0.2, random_state=91, stratify=y)
model = mlp(X_train_mlp, X_test_mlp, y_train_mlp, y_test_mlp)
dump(model, 'models/feature_mlp.joblib')

print("Getting features gl2vec")
gl2vec = kc.GL2Vec(dimensions=32)
X_train, X_test, y_train, y_test = embed(graphs, tww, gl2vec)
dump(gl2vec, 'embeddings/gl2vec.joblib')

model = rf(X_train, X_test, y_train, y_test, False)
dump(model, 'models/gl2vec_rf.joblib')

X_train_f = pd.concat([pd.DataFrame(X_train), X_train_rf.reset_index(drop=True)], axis=1, ignore_index=True)
X_test_f = pd.concat([pd.DataFrame(X_test), X_test_rf.reset_index(drop=True)], axis=1, ignore_index=True)

model = rf(X_train_f, X_test_f, y_train, y_test, False)
dump(model, 'models/gl2vec_rf_feature.joblib')

model = svc(X_train, X_test, y_train, y_test)
dump(model, 'models/gl2vec_svc.joblib')

X_train_f = pd.concat([pd.DataFrame(X_train), X_train_svc.reset_index(drop=True)], axis=1, ignore_index=True)
X_test_f = pd.concat([pd.DataFrame(X_test), X_test_svc.reset_index(drop=True)], axis=1, ignore_index=True)

model = svc(X_train_f, X_test_f, y_train, y_test)
dump(model, 'models/gl2vec_svc_feature.joblib')

model = mlp(X_train, X_test, y_train, y_test)
dump(model, 'models/gl2vec_mlp.joblib')

X_train_f = pd.concat([pd.DataFrame(X_train), X_train_mlp.reset_index(drop=True)], axis=1, ignore_index=True)
X_test_f = pd.concat([pd.DataFrame(X_test), X_test_mlp.reset_index(drop=True)], axis=1, ignore_index=True)

model = mlp(X_train_f, X_test_f, y_train, y_test)
dump(model, 'models/gl2vec_mlp_feature.joblib')


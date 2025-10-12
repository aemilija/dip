import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

#Duomenų rinkinio apdorojimas
#Nuskaitymas iš failo
with open("breast-cancer-wisconsin.data", "r", encoding="utf-8") as f:
    data = f.readlines()

np.random.seed(69)
#Sudedame duomenis į dataframe'ą
df = pd.DataFrame([x.strip().split(",") for x in data])

#Pakeičiame stulpelių pavadinimus
df.rename(columns={0: "id",
                   1: "clump_thickness",
                 2: "size_uniformity",
                 3: "uniformity_of_cell_size",
                 4: "marginal_adhesion",
                 5: "single_epithelial_cell_size",
                 6: "bare_nuclei",
                 7: "bland_chromatin",
                 8: "normal_nucleoli",
                 9: "mitoses",
                 10: "class"}, inplace=True)

#Išmetame eilutes su praleistomis reikšmėmis ir ID stulpelį, pakeičiame klasių reikšmes į 0 ir 1, permaišome eilutes atsitiktine tvarka
df = df.drop(columns=["id"])
df = df.replace("?", pd.NA).dropna()
df = df.apply(pd.to_numeric, errors="coerce")
df["class"] = df["class"].replace({2:0, 4:1})
df = df.sample(frac=1, random_state=67).reset_index(drop=True)

#Suskirstome duomenis į mokymo, validavimo ir testavimo rinkinius
training = df.iloc[:int(0.8*len(df)), :] #Gauname 546
validating = df.iloc[int(0.8*len(df)):int(0.9*len(df)), :] #Gauname 68
testing = df.iloc[int(0.9*len(df)):, :] #Gauname 68

#Išspaudiname kiek kokios klasės duomenų yra mokymo, validavimo ir testavimo rinkiniuose
print((training["class"] == 0).sum(), (training["class"] == 1).sum())
print((validating["class"] == 0).sum(), (validating["class"] == 1).sum())
print((testing["class"] == 0).sum(), (testing["class"] == 1).sum())

#Apibrėžiame sigmoidinę aktyvacijos funckiją
def sigmoid(a):
    return 1 / (1 + np.exp(-a))

#Apibrėžiame neurono funkciją
def neuron(df, w, b):
    a = np.dot(df, w) + b
    output = sigmoid(a)
    prediction = np.round(output, 0)
    return output, prediction

#Funkcija, inicijuojanti pradinius svorius ir bias
def initial_weights(size):
    np.random.seed(69)
    weights = np.round(np.random.uniform(-0.1, 0.1, size), 2)
    bias = np.round(np.random.uniform(-0.1, 0.1), 2)
    return weights, bias

print(initial_weights(9))
#Funkcija tikslumo skaičiavimui
def accuracy_count(true_labels, predictions):
    accuracy = np.mean(true_labels == predictions)
    return accuracy

#Paketinio gradientinio nusileidimo mokymas
def batch_gradient_descent(training_data, validation_data, learning_rate, num_epochs, error_threshold):
    np.random.seed(69)
    num_features = training_data.shape[1] - 1

    weights, bias = initial_weights(num_features) #svoriai ir biasas
    epoch = 0
    training_mse = np.inf

    #Saugome mokymo ir validavimo duomenų vidutinės kadratinės paklaidos bei tikslumą
    training_information = []
    validation_information = []

    #Ciklas, kuris vykdomas tol, kol pasiekiamas maksimalus epochų skaičius arba mokymo duomenų MSE yra mažesnė už nustatytą klaidos ribą
    while epoch < num_epochs and training_mse > error_threshold:

        #sumaisome duomenis mokymo
        training_data = training_data.sample(frac=1, random_state=67).reset_index(drop=True)

        #Nustatome bendrą paklaidą ir gradientų sumas
        total_error = 0
        gradient_sum = np.zeros(num_features)
        bias_gradient_sum = 0

        #Ciklas, kuris eina per visus mokymo duomenis
        indices = np.arange(len(training_data))
        np.random.shuffle(indices)

        for i in indices:
            x = training_data.iloc[i, :-1].values
            t = training_data.iloc[i, -1]

            y = neuron(x, weights, bias)[0]
            total_error += (t - y) ** 2

            #gradientus skaiciuojam viduj, nes batch gradient  atnaujinsim svorius po visu duomenu
            for k in range(num_features):
                gradient_sum[k] = gradient_sum[k] + (y-t) * y * (1-y) * x[k]
            bias_gradient_sum = bias_gradient_sum + (y-t) * y * (1 - y) #biaso atskirai, nes prie jo nera x-u

        #tik kai praeiname visus duomenis atnaujiname svorius i biasa
        for k in range(num_features):
            weights[k] = weights[k] - learning_rate * (gradient_sum[k] / len(training_data))
        #atnaujiname bias
        bias = bias - learning_rate * (bias_gradient_sum / len(training_data))

        #Apskaičiuojame mokymo duomenų vidutinę kvadratinę paklaidą
        training_mse = total_error / len(training_data)

        #Apskaičiuojame klasių prognozes ir tikslumą mokymo duomenyse
        training_predictions = neuron(training_data.iloc[:, :-1].values, weights, bias)[1] #Klasių prognozės mokymo duomenims
        training_accuracy = accuracy_count(training_data.iloc[:, -1].values, training_predictions) #Skaičiuojame tikslumą

        #Apskaičiuojame klasių prognozes ir tikslumą validavimo duomenyse
        validation_predictions_output = neuron(validation_data.iloc[:, :-1].values, weights, bias)[0] #Klasių prognozės validavimo duomenims
        validation_predictions_predict = neuron(validation_data.iloc[:, :-1].values, weights, bias)[1]
        validation_accuracy = accuracy_count(validation_data.iloc[:, -1].values, validation_predictions_predict) #Skaičiuojame tikslumą
        validation_mse = np.mean((validation_data.iloc[:, -1].values - validation_predictions_output) ** 2) #Apskaičiuojame validavimo duomenų vidutinę kvadratinę paklaidą

        #Visą informaciją apie mokymo ir validavimo duomenis išsaugom
        training_information.append((epoch, training_accuracy, training_mse))
        validation_information.append((epoch, validation_accuracy, validation_mse))

        epoch += 1

    # Gražiai išspausdinam
    print(f"Weights: {weights}\n"
          f"Bias: {bias}\n,"
          f"Epochs: {epoch}\n"
          f"Final Training MSE: {training_mse}\n",
          f"Final Validation MSE: {validation_mse}\n",
          f"Final Training Accuracy: {training_accuracy}\n",
          f"Final Validation Accuracy: {validation_accuracy}\n",
          f"Learning Rate: {learning_rate}\n")

    #Grąžiname reikalingus duomenis, laikom žodyne, kad patogiau būtų
    return {
        "weights": weights,
        "bias": bias,
        "epochs": epoch,
        "training_mse": training_mse,
        "validation_mse": validation_mse,
        "training_accuracies": training_accuracy,
        "validation_accuracies": validation_accuracy,
        "training_information": training_information,
        "validation_information": validation_information,
        "learning_rate": learning_rate
    }
np.random.seed(69)

# Stochastinis gradientinis nusileidimas
def stochastic_gradient_descent(training_data, validation_data, learning_rate, num_epochs, error_threshold):
    np.random.seed(69)

    num_features = training_data.shape[1] - 1
    weights, bias = initial_weights(num_features)
    epoch = 0
    training_mse = np.inf

    training_information = []
    validation_information = []

    #vykdom tol, kol pasiekiamas maksimalus epochų skaičius arba mokymo duomenų MSE yra mažesnė už nustatytą klaidos ribą
    while epoch < num_epochs and training_mse > error_threshold:
        total_error = 0

        #permaisom duomenis
        indices = np.arange(len(training_data))
        np.random.shuffle(indices)

        total_error = 0

        for i in indices:
            x = training_data.iloc[i, :-1].values
            t = training_data.iloc[i, -1]

            y = neuron(x, weights, bias)[0]

            total_error += (t - y) ** 2

            for k in range(num_features):
                weights[k] = weights[k] - learning_rate * (y - t) * y * (1 - y) *x[k]
            # atnaujiname bias
            bias = bias - learning_rate * (y - t) * y * (1 - y)  # biaso atskirai, nes prie jo nera x-u


        #Apskaičiuojame mokymo duomenų vidutinę kvadratinę paklaidą
        training_mse = total_error / len(training_data)

        #Apskaičiuojame klasių prognozes ir tikslumą mokymo duomenyse
        training_predictions = neuron(training_data.iloc[:, :-1].values, weights, bias)[1]  # Klasių prognozės mokymo duomenims
        training_accuracy = accuracy_count(training_data.iloc[:, -1].values, training_predictions)  # Skaičiuojame tikslumą

        #Apskaičiuojame klasių prognozes ir tikslumą validavimo duomenyse
        validation_predictions_output = neuron(validation_data.iloc[:, :-1].values, weights, bias)[
            0]  # Klasių prognozės validavimo duomenims
        validation_predictions_predict = neuron(validation_data.iloc[:, :-1].values, weights, bias)[1]
        validation_accuracy = accuracy_count(validation_data.iloc[:, -1].values,
                                             validation_predictions_predict)  # Skaičiuojame tikslumą
        validation_mse = np.mean((validation_data.iloc[:, -1].values - validation_predictions_output) ** 2)  # Apskaičiuojame validavimo duomenų vidutinę kvadratinę paklaidą

        #Visą informaciją apie mokymo ir validavimo duomenis išsaugom
        training_information.append((epoch, training_accuracy, training_mse))
        validation_information.append((epoch, validation_accuracy, validation_mse))

        epoch += 1

    #Gražiai išspausdinam
    print(f"Weights: {weights}\n"
          f"Bias: {bias}\n,"
          f"Epochs: {epoch}\n"
          f"Final Training MSE: {training_mse}\n",
          f"Final Validation MSE: {validation_mse}\n",
          f"Final Training Accuracy: {training_accuracy}\n",
          f"Final Validation Accuracy: {validation_accuracy}\n",
          f"Learning Rate: {learning_rate}\n")

    #Grąžiname reikalingus duomenis, laikom žodyne, kad patogiau būtų
    return {
        "weights": weights,
        "bias": bias,
        "epochs": epoch,
        "training_mse": training_mse,
        "validation_mse": validation_mse,
        "training_accuracies": training_accuracy,
        "validation_accuracies": validation_accuracy,
        "training_information": training_information,
        "validation_information": validation_information,
        "learning_rate": learning_rate
    }

def calculate_time(function):
    start_time = time.time()
    if function == "batch_gradient_descent":
        batch_gradient_descent(training, validating, 1, 400, 0)
    else:
        stochastic_gradient_descent(training, validating, 0.01, 100, 0)
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Execution time of {function}: {execution_time:.6f} seconds")
    return execution_time

def neuron_test(training_data, validation_data, testing_data, learning_rate, num_epochs, error_threshold, method):
    np.random.seed(69)
    if method == "batch_gradient_descent":
        training_output = batch_gradient_descent(training_data, validation_data, learning_rate, num_epochs, error_threshold)
    else:
        training_output = stochastic_gradient_descent(training_data, validation_data, learning_rate, num_epochs, error_threshold)

    w = training_output["weights"]
    b = training_output["bias"]

    x_testing = testing_data.iloc[:, :-1].values
    t_testing = testing_data.iloc[:, -1].values

    y_testing_continuous, y_testing_class = neuron(x_testing, w, b)

    m = len(x_testing)
    total_error = np.sum((t_testing - y_testing_continuous) ** 2)
    testing_mse = total_error / m
    testing_accuracy = accuracy_count(t_testing, y_testing_class)

    print(f"Method: {method}\n"
          f"Weights: {w}\n"
          f"Bias: {b}\n"
          f"Testing MSE: {testing_mse}\n"
          f"Testing Accuracy: {testing_accuracy}\n"
          f"Class Predictions: {y_testing_class}\n")

    return {
        "weights": w,
        "bias": b,
        "method": method,
        "test_classes": y_testing_class,
        "test_mse": total_error
    }

results_stochastic = stochastic_gradient_descent(training, validating, learning_rate=0.1, num_epochs=500, error_threshold=0)
results_batch = batch_gradient_descent(training, validating, learning_rate=0.1, num_epochs=500, error_threshold=0)

def plot_mse(results, title):
    train_info = np.array(results["training_information"])
    val_info = np.array(results["validation_information"])

    epochs = train_info[:, 0]
    training_mse = train_info[:, 2]
    validation_mse = val_info[:, 2]

    plt.figure(figsize=(8, 8))
    plt.plot(epochs, training_mse, label="Training MSE", linewidth=2)
    plt.plot(epochs, validation_mse, label="Validation MSE", linewidth=2)
    plt.xlabel("Epochų skaičius")
    plt.ylabel("Vidutinė kvadratinė paklaida (MSE)")
    plt.title(f"Vidutinė kvadratinė paklaida (MSE) per epochas \n({title})")
    plt.legend()
    plt.grid(True)

def plot_accuracy(results, title):
    train_info = np.array(results["training_information"])
    val_info = np.array(results["validation_information"])

    epochs = train_info[:, 0]
    training_accuracy = train_info[:, 1]
    validation_accuracy = val_info[:, 1]

    plt.figure(figsize=(8, 8))
    plt.plot(epochs, training_accuracy, label="Training Accuracy", linewidth=2)
    plt.plot(epochs, validation_accuracy, label="Validation Accuracy", linewidth=2)
    plt.xlabel("Epochų skaičius")
    plt.ylabel("Tikslumas")
    plt.title(f"Tikslumas per epochas \n({title})")
    plt.legend()
    plt.grid(True)

plot_mse(results_stochastic, "Stochastinis gradientinis nusileidimas")
plt.savefig("sgn_mse.png", dpi=300, bbox_inches="tight")
plot_mse(results_batch, "Paketinis gradientinis nusileidimas")
plt.savefig("pgn_mse.png", dpi=300, bbox_inches="tight")

plot_accuracy(results_stochastic, "Stochastinis gradientinis nusileidimas")
plt.savefig("sgn_accuracy.png", dpi=300, bbox_inches="tight")
plot_accuracy(results_batch, "Paketinis gradientinis nusileidimas")
plt.savefig("pgn_accuracy.png", dpi=300, bbox_inches="tight")

#rezultatu priklausomybe nuo skirtingu mokymosi greiciu
learning_rates = [0.01, 0.1, 0.2]
results_dict = {}

for lr in learning_rates:
    results = stochastic_gradient_descent(training, validating, learning_rate=lr, num_epochs=500, error_threshold=0)
    results_dict[lr] = results

def plot_many_mse(results, title):
    plt.figure(figsize=(8,8))

    for lr, results in results_dict.items():
        train_info = np.array(results["training_information"])
        epochs = train_info[:, 0]
        training_mse = train_info[:, 2]

        plt.plot(epochs, training_mse, label=f"Mokymosi greitis = {lr}", linewidth=2)

    plt.xlabel("Epochų skaičius")
    plt.ylabel("Vidutinė kvadratinė paklaida (MSE)")
    plt.title(f"MSE pokytis skirtingiems mokymosi greičiams\n({title})")
    plt.legend()
    plt.grid(True)

def plot_many_accuracy(results_dict, title):
    plt.figure(figsize=(8,8))

    for lr, results in results_dict.items():
        train_info = np.array(results["training_information"])
        val_info = np.array(results["validation_information"])

        epochs_t = train_info[:, 0]
        training_acc = train_info[:, 1]
        plt.plot(epochs_t, training_acc, label=f"Mokymosi greitis = {lr}", linewidth=2)

    plt.xlabel("Epochų skaičius")
    plt.ylabel("Tikslumas")
    plt.title(f"Tikslumo pokytis skirtingiems mokymosi greičiams\n({title})")
    plt.legend()
    plt.grid(True)

plot_many_mse(results_dict, "Stochastinis gradientinis nusileidimas")
plt.savefig("sgn_many_mse.png", dpi=300, bbox_inches="tight")
plot_many_accuracy(results_dict, "Stochastinis gradientinis nusileidimas")
plt.savefig("sgn_many_accuracy.png", dpi=300, bbox_inches="tight")

results_dict = {}
for lr in learning_rates:
    results = batch_gradient_descent(training, validating, learning_rate=lr, num_epochs=500, error_threshold=0)
    results_dict[lr] = results

plot_many_mse(results_dict, "Paketinis gradientinis nusileidimas")
plt.savefig("pgn_many_mse.png", dpi=300, bbox_inches="tight")
plot_many_accuracy(results_dict, "Paketinis gradientinis nusileidimas")
plt.savefig("pgn_many_accuracy.png", dpi=300, bbox_inches="tight")
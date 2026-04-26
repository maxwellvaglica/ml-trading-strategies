
import math
import sys
import numpy as np
import LinRegLearner as lrl
import DTLearner as dtl
import RTLearner as rtl
import BagLearner as bl
import matplotlib.pyplot as plt
import time

if __name__ == "__main__":
    inf = open(sys.argv[1])
    data = np.array(
        [list(map(str, s.strip().split(","))) for s in inf.readlines()]
    )
    if 'date' in data[0]:
        data = data[1:, 1:]
    data = data.astype(float)
    np.random.shuffle(data)
    train_rows = int(0.6 * data.shape[0])
    test_rows = data.shape[0] - train_rows
    train_x = data[:train_rows, 0:-1]
    train_y = data[:train_rows, -1]
    test_x = data[train_rows:, 0:-1]
    test_y = data[train_rows:, -1]
    learner = dtl.DTLearner(verbose=True, leaf_size=1)
    learner.add_evidence(train_x, train_y)
    pred_y = learner.query(train_x)
    rmse = math.sqrt(((train_y - pred_y) ** 2).sum() / train_y.shape[0])
    c = np.corrcoef(pred_y, y=train_y)
    test_pred_y = learner.query(test_x)
    test_rmse = math.sqrt(((test_y - test_pred_y) ** 2).sum() / test_y.shape[0])
    test_c = np.corrcoef(test_pred_y, y=test_y)

    with open('p3_results.txt', 'w') as f:
            f.write("=====DTLEARNER=====\n\n")
            f.write("leaf_size=1\n\n")
            f.write(f"==IN SAMPLE RESULTS==\n")
            f.write(f"RMSE: {rmse}\n")
            f.write(f"corr: {c[0,1]}\n\n")
            f.write(f"==OUT OF SAMPLE RESULTS==\n")
            f.write(f"RMSE: {test_rmse}\n")
            f.write(f"corr: {test_c[0,1]}\n\n")

    in_sample_rmses = np.array([])
    out_of_sample_rmses = np.array([])
    in_sample_corrs = np.array([])
    out_of_sample_corrs = np.array([])
    for i in range(1, 100):
        learner = dtl.DTLearner(verbose=True, leaf_size=i)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)
        rmse = math.sqrt(((train_y - pred_y) ** 2).sum() / train_y.shape[0])
        c = np.corrcoef(pred_y, y=train_y)
        test_pred_y = learner.query(test_x)
        test_rmse = math.sqrt(((test_y - test_pred_y) ** 2).sum() / test_y.shape[0])
        test_c = np.corrcoef(test_pred_y, y=test_y)
        in_sample_rmses = np.append(in_sample_rmses, rmse)
        out_of_sample_rmses = np.append(out_of_sample_rmses, test_rmse)
        in_sample_corrs = np.append(in_sample_corrs, c[0,1])
        out_of_sample_corrs = np.append(out_of_sample_corrs, test_c[0,1])

    with open('p3_results.txt', 'a') as f:
        f.write("=====DTLEARNER=====\n\n")
        f.write("leaf_size=1-100\n\n")
        f.write(f"==IN SAMPLE RESULTS==\n")
        f.write(f"RMSE: {in_sample_rmses}\n")
        f.write(f"corr: {in_sample_corrs}\n\n")
        f.write(f"==OUT OF SAMPLE RESULTS==\n")
        f.write(f"RMSE: {out_of_sample_rmses}\n")
        f.write(f"corr: {out_of_sample_corrs}\n\n")

    plt.plot(range(1, 100), in_sample_rmses, label='in sample')
    plt.plot(range(1, 100), out_of_sample_rmses, label='out of sample')
    plt.xlabel('leaf size')
    plt.ylabel('RMSE')
    plt.title('DTLearner RMSE vs Leaf Size')
    plt.legend()
    plt.savefig('images/DTLearner_RMSE_vs_Leaf_Size.png')

    in_sample_rmses = np.array([])
    out_of_sample_rmses = np.array([])
    in_sample_corrs = np.array([])
    out_of_sample_corrs = np.array([])
    for i in range(1, 100):
        learner = bl.BagLearner(learner=dtl.DTLearner, bags=40, kwargs={'leaf_size': i})  # create a DTLearner
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)
        rmse = math.sqrt(((train_y - pred_y) ** 2).sum() / train_y.shape[0])
        c = np.corrcoef(pred_y, y=train_y)
        test_pred_y = learner.query(test_x)
        test_rmse = math.sqrt(((test_y - test_pred_y) ** 2).sum() / test_y.shape[0])
        test_c = np.corrcoef(test_pred_y, y=test_y)
        in_sample_rmses = np.append(in_sample_rmses, rmse)
        out_of_sample_rmses = np.append(out_of_sample_rmses, test_rmse)
        in_sample_corrs = np.append(in_sample_corrs, c[0, 1])
        out_of_sample_corrs = np.append(out_of_sample_corrs, test_c[0, 1])

    with open('p3_results.txt', 'a') as f:
        f.write("=====BAGLEARNER=====\n\n")
        f.write("leaf_size=1-100\n\n")
        f.write("bags=50\n\n")
        f.write(f"==IN SAMPLE RESULTS==\n")
        f.write(f"RMSE: {in_sample_rmses}\n")
        f.write(f"corr: {in_sample_corrs}\n\n")
        f.write(f"==OUT OF SAMPLE RESULTS==\n")
        f.write(f"RMSE: {out_of_sample_rmses}\n")
        f.write(f"corr: {out_of_sample_corrs}\n\n")
    plt.clf()
    plt.plot(range(1, 100), in_sample_rmses, label='in sample')
    plt.plot(range(1, 100), out_of_sample_rmses, label='out of sample')
    plt.xlabel('leaf size')
    plt.ylabel('RMSE')
    plt.title('BagLearner (DTLearner) RMSE vs Leaf Size')
    plt.legend()
    plt.savefig('images/BagLearner_RMSE_vs_Leaf_Size.png')

    np.random.shuffle(data)
    train_rows = int(0.6 * data.shape[0])
    test_rows = data.shape[0] - train_rows
    train_x = data[:train_rows, 0:-1]
    train_y = data[:train_rows, -1]
    test_x = data[train_rows:, 0:-1]
    test_y = data[train_rows:, -1]
    in_sample_r_squared = np.array([])
    out_of_sample_r_squared = np.array([])
    for i in range(1, 100):
        learner = dtl.DTLearner(verbose=True, leaf_size=i)  # create a DTLearner
        learner.add_evidence(train_x, train_y)  # train it
        pred_y = learner.query(train_x)  # get the predictions
        r_squared = 1 - (np.sum((train_y - pred_y) ** 2) / np.sum((train_y - np.mean(train_y)) ** 2))
        test_pred_y = learner.query(test_x)  # get the predictions
        test_r_squared = 1 - (np.sum((test_y - test_pred_y) ** 2) / np.sum((test_y - np.mean(test_y)) ** 2))
        in_sample_r_squared = np.append(in_sample_r_squared, r_squared)
        out_of_sample_r_squared = np.append(out_of_sample_r_squared, test_r_squared)

    with open('p3_results.txt', 'a') as f:
        f.write("=====DTLEARNER=====\n\n")
        f.write("leaf_size=1-100\n\n")
        f.write(f"==IN SAMPLE RESULTS==\n")
        f.write(f"R-Squared STATISTIC: {in_sample_r_squared}\n")
        f.write(f"==OUT OF SAMPLE RESULTS==\n")
        f.write(f"R-Squared STATISTIC: {out_of_sample_r_squared}\n")
    plt.clf()
    plt.plot(range(1, 100), in_sample_r_squared, label='DTLearner in sample')
    plt.plot(range(1, 100), out_of_sample_r_squared, label='DTLearner out of sample')

    in_sample_r_squared = np.array([])
    out_of_sample_r_squared = np.array([])
    for i in range(1, 100):
        learner = rtl.RTLearner(verbose=True, leaf_size=i)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)
        r_squared = 1 - (np.sum((train_y - pred_y) ** 2) / np.sum((train_y - np.mean(train_y)) ** 2))
        test_pred_y = learner.query(test_x)
        test_r_squared = 1 - (np.sum((test_y - test_pred_y) ** 2) / np.sum((test_y - np.mean(test_y)) ** 2))
        in_sample_r_squared = np.append(in_sample_r_squared, r_squared)
        out_of_sample_r_squared = np.append(out_of_sample_r_squared, test_r_squared)

    with open('p3_results.txt', 'a') as f:
        f.write("=====RTLEARNER=====\n\n")
        f.write("leaf_size=1-100\n\n")
        f.write(f"==IN SAMPLE RESULTS==\n")
        f.write(f"R-Squared STATISTIC: {in_sample_r_squared}\n")
        f.write(f"==OUT OF SAMPLE RESULTS==\n")
        f.write(f"R-Squared STATISTIC: {out_of_sample_r_squared}\n")
    plt.plot(range(1, 100), in_sample_r_squared, label='RTLearner in sample')
    plt.plot(range(1, 100), out_of_sample_r_squared, label='RTLearner out of sample')
    plt.xlabel('leaf size')
    plt.ylabel('R-Squared')
    plt.title('DTLearner vs RTLearner (R-Squared vs Leaf Size)')
    plt.legend()
    plt.savefig('images/RTLearner_vs_DTLearner_r_squared_statistic.png')

    in_sample_mae = np.array([])
    out_of_sample_mae = np.array([])
    for i in range(1, 100):
        learner = dtl.DTLearner(verbose=True, leaf_size=i)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)
        mae = np.mean(np.abs(train_y - pred_y))
        test_pred_y = learner.query(test_x)
        test_mae = np.mean(np.abs(test_y - test_pred_y))
        in_sample_mae = np.append(in_sample_mae, mae)
        out_of_sample_mae = np.append(out_of_sample_mae, test_mae)

    with open('p3_results.txt', 'a') as f:
        f.write("=====DTLEARNER=====\n\n")
        f.write("leaf_size=1-100\n\n")
        f.write(f"==IN SAMPLE RESULTS==\n")
        f.write(f"MAE: {in_sample_mae}\n")
        f.write(f"==OUT OF SAMPLE RESULTS==\n")
        f.write(f"MAE: {out_of_sample_mae}\n")
    plt.clf()
    plt.plot(range(1, 100), in_sample_mae, label='DTLearner in sample')
    plt.plot(range(1, 100), out_of_sample_mae, label='DTLearner out of sample')

    in_sample_mae = np.array([])
    out_of_sample_mae = np.array([])
    for i in range(1, 100):
        learner = rtl.RTLearner(verbose=True, leaf_size=i)
        learner.add_evidence(train_x, train_y)
        pred_y = learner.query(train_x)
        mae = np.mean(np.abs(train_y - pred_y))
        test_pred_y = learner.query(test_x)
        test_mae = np.mean(np.abs(test_y - test_pred_y))
        in_sample_mae = np.append(in_sample_mae, mae)
        out_of_sample_mae = np.append(out_of_sample_mae, test_mae)

    with open('p3_results.txt', 'a') as f:
        f.write("=====RTLEARNER=====\n\n")
        f.write("leaf_size=1-100\n\n")
        f.write(f"==IN SAMPLE RESULTS==\n")
        f.write(f"MAE: {in_sample_mae}\n")
        f.write(f"==OUT OF SAMPLE RESULTS==\n")
        f.write(f"MAE: {out_of_sample_mae}\n")
    plt.plot(range(1, 100), in_sample_mae, label='RTLearner in sample')
    plt.plot(range(1, 100), out_of_sample_mae, label='RTLearner out of sample')
    plt.xlabel('leaf size')
    plt.ylabel('MAE')
    plt.title('DTLearner vs RTLearner (MAE vs Leaf Size)')
    plt.legend()
    plt.savefig('images/RTLearner_vs_DTLearner_MAE.png')


    time_to_train = np.array([])
    for i in range(1, 100):
        learner = dtl.DTLearner(verbose=True, leaf_size=i)
        time_start = time.time()
        learner.add_evidence(train_x, train_y)
        time_end = time.time()
        time_to_train = np.append(time_to_train, time_end - time_start)
    plt.clf()
    plt.plot(range(1, 100), time_to_train, label='DTLearner')

    time_to_train = np.array([])
    for i in range(1, 100):
        learner = rtl.RTLearner(verbose=True, leaf_size=i)
        time_start = time.time()
        learner.add_evidence(train_x, train_y)
        time_end = time.time()
        time_to_train = np.append(time_to_train, time_end - time_start)
    plt.plot(range(1, 100), time_to_train, label='RTLearner')
    plt.xlabel('leaf size')
    plt.ylabel('build time (s)')
    plt.title('DTLearner vs RTLearner (Tree Build Time vs Leaf Size)')
    plt.legend()
    plt.savefig('images/RTLearner_vs_DTLearner_Tree_Build_Time.png')

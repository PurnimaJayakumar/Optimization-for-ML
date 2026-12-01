clc
clear all
close all
%% 1. Load Dataset

data = readtable('train.csv');

% Display dataset dimensions
disp('Dataset dimensions:');
disp(size(data));

% Check for missing values
missingValues = sum(ismissing(data),'all');
fprintf('Missing values: %d\n',missingValues);

% Separate input features and target
X = data{:,1:end-1};
y = data.critical_temp;

% Dimensions
[N,d] = size(X);

fprintf('Number of observations: %d\n',N);
fprintf('Number of features: %d\n',d);


%% 2. Split Dataset (70:15:15)

rng(42);                  % For reproducibility

% Generate random indices
indices = randperm(N);

% Calculate subset sizes
nTrain = floor(0.70*N);
nVal   = floor(0.15*N);
nTest  = N - nTrain - nVal;

% Assign indices
idxTrain = indices(1:nTrain);
idxVal   = indices(nTrain+1:nTrain+nVal);
idxTest  = indices(nTrain+nVal+1:end);

% training dataset
X_train = X(idxTrain,:);
y_train = y(idxTrain);

% validation dataset
X_val = X(idxVal,:);
y_val = y(idxVal);

% testing dataset
X_test = X(idxTest,:);
y_test = y(idxTest);

% Display dimensions
fprintf('\nTraining set:   %d observations\n',size(X_train,1));
fprintf('Validation set: %d observations\n',size(X_val,1));
fprintf('Testing set:    %d observations\n',size(X_test,1));

fprintf('Total observations: %d\n', ...
    size(X_train,1)+size(X_val,1)+size(X_test,1));

%% 3. Feature Standardization

% Calculate mean and standard deviation from training data
mu = mean(X_train,1);
sigma = std(X_train,0,1);

% Handle constant features
sigma(sigma == 0) = 1;

% Standardize all three datasets
X_train = (X_train-mu)./sigma;
X_val   = (X_val-mu)./sigma;
X_test  = (X_test-mu)./sigma;

fprintf('\nFeature standardization completed.\n');

%% 4. Correlation Analysis

% Calculate pairwise correlation matrix
R = corr(X_train);

%% 5. Highly Correlated Feature Pairs

threshold = 0.95;

% Identify pairs above threshold
[row,col] = find(triu(abs(R) > threshold,1));

% Get feature names
featureNames = data.Properties.VariableNames(1:end-1);

% Create results table
correlatedPairs = table( ...
    featureNames(row)', ...
    featureNames(col)', ...
    R(sub2ind(size(R),row,col)), ...
    'VariableNames', ...
    {'Feature1','Feature2','Correlation'});

fprintf('\nHighly correlated feature pairs:\n');
disp(correlatedPairs);

fprintf('Number of highly correlated pairs: %d\n', ...
    height(correlatedPairs));

%% 6. Matrix Rank and Condition Number

% Calculate Hessian of unregularized least squares
H = (X_train' * X_train)/size(X_train,1);

% Matrix rank
matrixRank = rank(X_train);

fprintf('\nNumber of features: %d\n',d);
fprintf('Matrix rank: %d\n',matrixRank);
fprintf('Rank deficiency: %d\n',d-matrixRank);

% Condition number
conditionNumber = cond(H);

fprintf('Condition number: %.4e\n',conditionNumber);

%% 7. Model Training

X_train_gd = [ones(size(X_train,1),1), X_train];
X_val_gd   = [ones(size(X_val,1),1), X_val];
X_test_gd  = [ones(size(X_test,1),1), X_test];

theta0 = zeros(size(X_train_gd,2),1);

lambda = 0.01;
alpha = 0.01;

% Fixed Step-Size Gradient Descent
theta_history_fixed = theta0;

[theta_fixed, cost_fixed, iters_fixed, ...
    theta_history_fixed, cost_history_fixed] = ...
    gd_fixed(X_train_gd,y_train,theta0,alpha, ...
    theta_history_fixed,lambda);

% Armijo Backtracking
theta_history_armijo = theta0;

[theta_armijo, cost_armijo, iters_armijo, ...
    theta_history_armijo, cost_history_armijo] = ...
    gd_armijobacktrack(X_train_gd,y_train,theta0, ...
    theta_history_armijo,lambda);

% Conjugate Gradient
theta_history_cg = theta0;

[theta_cg, cost_cg, iters_cg, ...
    theta_history_cg, cost_history_cg] = ...
    conjugate_gradient(X_train_gd,y_train,theta0, ...
    theta_history_cg,lambda);
%% 8. Predictions

y_train_pred_fixed = X_train_gd*theta_fixed;
y_val_pred_fixed   = X_val_gd*theta_fixed;
y_test_pred_fixed  = X_test_gd*theta_fixed;

y_train_pred_armijo = X_train_gd*theta_armijo;
y_val_pred_armijo   = X_val_gd*theta_armijo;
y_test_pred_armijo  = X_test_gd*theta_armijo;

y_train_pred_cg = X_train_gd*theta_cg;
y_val_pred_cg   = X_val_gd*theta_cg;
y_test_pred_cg  = X_test_gd*theta_cg;

%% 9. Performance Evaluation (RMSE)
%% 9. Performance Evaluation

RMSE = @(y,yp) sqrt(mean((y-yp).^2));

Results = table( ...
    [RMSE(y_train,y_train_pred_fixed); RMSE(y_val,y_val_pred_fixed); RMSE(y_test,y_test_pred_fixed)], ...
    [RMSE(y_train,y_train_pred_armijo); RMSE(y_val,y_val_pred_armijo); RMSE(y_test,y_test_pred_armijo)], ...
    [RMSE(y_train,y_train_pred_cg); RMSE(y_val,y_val_pred_cg); RMSE(y_test,y_test_pred_cg)], ...
    'VariableNames',{'FixedStep','Armijo','ConjugateGradient'}, ...
    'RowNames',{'Training','Validation','Testing'});

disp(Results);

%% 10. Display Results

fprintf('\n========== MODEL TRAINING RESULTS ==========\n');

fprintf('\nFixed Step-Size:\n');
fprintf('Iterations: %d\n',iters_fixed);
fprintf('Final Training Cost: %.6f\n',cost_fixed);

fprintf('\nArmijo Backtracking:\n');
fprintf('Iterations: %d\n',iters_armijo);
fprintf('Final Training Cost: %.6f\n',cost_armijo);

fprintf('\nConjugate Gradient:\n');
fprintf('Iterations: %d\n',iters_cg);
fprintf('Final Training Cost: %.6f\n',cost_cg);

fprintf('\n========== PERFORMANCE METRICS ==========\n');
disp(Results);

%% 11. Cost Convergence Comparison

figure;

subplot(1,3,1);
plot(0:length(cost_history_fixed)-1,cost_history_fixed,'LineWidth',1.5);
xlabel('Iteration');
ylabel('Ridge Cost');
title('Fixed Step-Size');
grid on;

subplot(1,3,2);
plot(0:length(cost_history_armijo)-1,cost_history_armijo,'LineWidth',1.5);
xlabel('Iteration');
ylabel('Ridge Cost');
title('Armijo Backtracking');
grid on;

subplot(1,3,3);
plot(0:length(cost_history_cg)-1,cost_history_cg,'LineWidth',1.5);
xlabel('Iteration');
ylabel('Ridge Cost');
title('Conjugate Gradient');
grid on;

sgtitle('Convergence Comparison');
%% 12. Actual vs Predicted Values

figure;

lims = [min(y_test),max(y_test)];

subplot(1,3,1);
scatter(y_test,y_test_pred_fixed,10,'filled');
hold on;
plot(lims,lims,'r--','LineWidth',1.5);
xlabel('Actual');
ylabel('Predicted');
title('Fixed Step-Size');
grid on;

subplot(1,3,2);
scatter(y_test,y_test_pred_armijo,10,'filled');
hold on;
plot(lims,lims,'r--','LineWidth',1.5);
xlabel('Actual');
ylabel('Predicted');
title('Armijo');
grid on;

subplot(1,3,3);
scatter(y_test,y_test_pred_cg,10,'filled');
hold on;
plot(lims,lims,'r--','LineWidth',1.5);
xlabel('Actual');
ylabel('Predicted');
title('Conjugate Gradient');
grid on;

sgtitle('Actual vs Predicted (Test Dataset)');
%% 13. Residual Analysis

residuals_fixed = y_test-y_test_pred_fixed;
residuals_armijo = y_test-y_test_pred_armijo;
residuals_cg = y_test-y_test_pred_cg;

figure;

subplot(1,3,1);
histogram(residuals_fixed,50);
title('Fixed Step-Size');
xlabel('Residual');
ylabel('Frequency');
grid on;

subplot(1,3,2);
histogram(residuals_armijo,50);
title('Armijo');
xlabel('Residual');
grid on;

subplot(1,3,3);
histogram(residuals_cg,50);
title('Conjugate Gradient');
xlabel('Residual');
grid on;

sgtitle('Test Residual Distributions');

figure;

subplot(1,3,1);
scatter(y_test_pred_fixed,residuals_fixed,10,'filled');
yline(0,'r--');
title('Fixed Step-Size');
xlabel('Predicted');
ylabel('Residual');
grid on;

subplot(1,3,2);
scatter(y_test_pred_armijo,residuals_armijo,10,'filled');
yline(0,'r--');
title('Armijo');
xlabel('Predicted');
grid on;

subplot(1,3,3);
scatter(y_test_pred_cg,residuals_cg,10,'filled');
yline(0,'r--');
title('Conjugate Gradient');
xlabel('Predicted');
grid on;

sgtitle('Residuals vs Predicted Values');
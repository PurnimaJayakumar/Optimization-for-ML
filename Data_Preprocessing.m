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

%% 7. Model Training using Fixed Step-Size Gradient Descent

% Add intercept column
X_train_gd = [ones(size(X_train,1),1), X_train];
X_val_gd   = [ones(size(X_val,1),1), X_val];
X_test_gd  = [ones(size(X_test,1),1), X_test];

% Initial parameters
theta0 = zeros(size(X_train_gd,2),1);

% Hyperparameters
lambda = 0.01;
alpha = 0.01;
theta_history = theta0;

% Train model
[theta_opt, train_cost, iters, theta_history] = ...
    gd_fixed(X_train_gd, y_train, theta0, alpha, theta_history, lambda);

%% 8. Predictions

y_train_pred = X_train_gd * theta_opt;
y_val_pred   = X_val_gd * theta_opt;
y_test_pred  = X_test_gd * theta_opt;

%% 9. Performance Evaluation (RMSE)

RMSE = @(y,yp) sqrt(mean((y-yp).^2));

train_RMSE = RMSE(y_train,y_train_pred);
val_RMSE   = RMSE(y_val,y_val_pred);
test_RMSE  = RMSE(y_test,y_test_pred);

%% 10. Display Results

fprintf('\n========== MODEL TRAINING RESULTS ==========\n');

fprintf('\nIterations: %d\n',iters);
fprintf('Final Training Cost: %.6f\n',train_cost);

fprintf('\nOptimal Parameters:\n');
disp(theta_opt);

fprintf('\n========== PERFORMANCE METRICS ==========\n');

Results = table( ...
    [train_RMSE; val_RMSE; test_RMSE], ...
    'VariableNames',{'RMSE'}, ...
    'RowNames',{'Training','Validation','Testing'});

disp(Results);

%% 11. Cost Convergence Plot

cost_history = zeros(1,size(theta_history,2));

for k = 1:size(theta_history,2) cost_history(k) = 1/(2*length(y_train))* ...
        sum((X_train_gd*theta_history(:,k)-y_train).^2) + ...
        lambda/2*(theta_history(:,k)'*theta_history(:,k));
end

figure;
plot(0:length(cost_history)-1,cost_history,'LineWidth',1.5);
xlabel('Iteration');
ylabel('Ridge Cost');
title('Gradient Descent Convergence');
grid on;

%% 12. Actual vs Predicted Values

figure;
scatter(y_test,y_test_pred,10,'filled');
hold on;

lims = [min(y_test),max(y_test)];
plot(lims,lims,'r--','LineWidth',1.5);

xlabel('Actual Critical Temperature');
ylabel('Predicted Critical Temperature');
title('Actual vs Predicted (Test Dataset)');
legend('Predictions','Ideal Prediction','Location','best');
grid on;

%% 13. Residual Analysis

residuals = y_test-y_test_pred;

figure;
histogram(residuals,50);
xlabel('Residual');
ylabel('Frequency');
title('Test Residual Distribution');
grid on;

figure;
scatter(y_test_pred,residuals,10,'filled');
yline(0,'r--');
xlabel('Predicted Critical Temperature');
ylabel('Residual');
title('Residuals vs Predicted Values');
grid on;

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



%% 6. Model Training

X_train_gd = [ones(size(X_train,1),1), X_train];
X_val_gd   = [ones(size(X_val,1),1), X_val];
X_test_gd  = [ones(size(X_test,1),1), X_test];

theta0 = zeros(size(X_train_gd,2),1);

N_train = size(X_train_gd,1);

Ridge_Cost = @(X,y,N,lambda,theta) ...
    1/(2*N)*(X*theta-y)'*(X*theta-y) ...
    + lambda/2*(theta(2:end)'*theta(2:end));
H = @(X,y,N,lambda,theta) ...
    1/N*X'*X + lambda*diag([0;ones(size(X,2)-1,1)]);
Ridge_Grad = @(X,y,N,lambda,theta) ...
    1/N*X'*(X*theta-y) + lambda*[0;theta(2:end)];


%% 7. Matrix Rank and Condition Number

% Calculate Hessian of unregularized least squares
H_unreg = (X_train_gd' * X_train_gd)/N_train;

% Matrix rank
matrixRank = rank(X_train_gd);

fprintf('\nNumber of parameters (including intercept): %d\n',size(X_train_gd,2))
% Condition number of Hessian
conditionNumber = cond(H_unreg);
fprintf('Condition number of Hessian: %.4e\n',conditionNumber);


%% 8. Ridge Regularization Parameter Selection - Validation RMSE

lambda_values = [1e-2, 1e-1, 1, 10];

nLambda = length(lambda_values);

validation_RMSE = zeros(nLambda,1);

for i = 1:nLambda

    lambda_test = lambda_values(i);

    % Closed-form solution for current lambda
    theta_star_lambda = ...
        H(X_train_gd,y_train,N_train,lambda_test,theta0) ...
        \ (X_train_gd'*y_train/N_train);

    % Validation predictions
    y_val_pred_lambda = X_val_gd*theta_star_lambda;

    % Validation RMSE
    validation_RMSE(i) = ...
        sqrt(mean((y_val_pred_lambda-y_val).^2));

end

Lambda_Results = table(lambda_values',validation_RMSE, ...
    'VariableNames',{'Lambda','Validation_RMSE'});

disp('========== LAMBDA SELECTION RESULTS ==========')
disp(Lambda_Results)

% Select lambda with minimum validation RMSE
[minimum_validation_RMSE,best_index] = min(validation_RMSE);

best_lambda = lambda_values(best_index);

fprintf('\nSelected lambda: %.4g\n',best_lambda);
fprintf('Minimum validation RMSE: %.6f\n', ...
    minimum_validation_RMSE);

lambda = best_lambda;


%% 9. Closed-Form

% Closed-form optimal theta
theta_star = ...
    H(X_train_gd,y_train,N_train,lambda,theta0) ...
    \ (X_train_gd'*y_train/N_train);

% Optimal ridge cost
f_star = Ridge_Cost(X_train_gd,y_train,N_train,lambda,theta_star);

fprintf('\n========== CLOSED-FORM OPTIMAL SOLUTION ==========\n');

fprintf('Selected lambda: %.6g\n',lambda);
fprintf('Optimal cost f*: %.10f\n',f_star);

disp('Optimal theta:')
disp(theta_star)


%% 10. Final Optimizer Training
alpha = 0.01;
% Fixed Step GD
theta_history_fixed = theta0;
tic
[theta_fixed,cost_fixed,iters_fixed,theta_history_fixed,cost_history_fixed] = ...
    gd_fixed(X_train_gd,y_train,theta0,alpha,theta_history_fixed,lambda);
time_fixed = toc;


% Exact Line Search GD
theta_history_exact = theta0;

tic
[theta_exact,cost_exact,iters_exact,theta_history_exact,cost_history_exact] = ...
    gd_exact(X_train_gd,y_train,theta0,theta_history_exact,lambda);
time_exact = toc;


% Armijo GD
theta_history_armijo = theta0;
tic
[theta_armijo,cost_armijo,iters_armijo,theta_history_armijo,cost_history_armijo] = ...
    gd_armijobacktrack(X_train_gd,y_train,theta0,theta_history_armijo,lambda);
time_armijo = toc;

% Conjugate Gradient
theta_history_cg = theta0;
tic
[theta_cg,cost_cg,iters_cg,theta_history_cg,cost_history_cg] = ...
    conjugate_gradient(X_train_gd,y_train,theta0,theta_history_cg,lambda);
time_cg = toc;

% Wolfe GD
theta_history_wolfe = theta0;
tic
[theta_wolfe,cost_wolfe,iters_wolfe,theta_history_wolfe,cost_history_wolfe] = ...
    gd_wolfe(X_train_gd,y_train,theta0,theta_history_wolfe,lambda);
time_wolfe = toc;

% Newton
theta_history_newton = theta0;
tic
[theta_newton,cost_newton,iters_newton,theta_history_newton,cost_history_newton] = ...
    newton(X_train_gd,y_train,theta0,theta_history_newton,lambda);
time_newton = toc;

% BFGS
theta_history_bfgs = theta0;
tic
[theta_bfgs,cost_bfgs,iters_bfgs,theta_history_bfgs,cost_history_bfgs] = ...
    bfgs(X_train_gd,y_train,theta0,theta_history_bfgs,lambda);
time_bfgs = toc;

% L-BFGS
theta_history_lbfgs = theta0;
tic
[theta_lbfgs,cost_lbfgs,iters_lbfgs,theta_history_lbfgs,cost_history_lbfgs] = ...
    lbfgs(X_train_gd,y_train,theta0,theta_history_lbfgs,lambda);
time_lbfgs = toc;

% Adam
theta_history_adam = theta0;
tic
[theta_adam,cost_adam,iters_adam,theta_history_adam,cost_history_adam] = ...
    adam(X_train_gd,y_train,theta0,alpha,theta_history_adam,lambda);
time_adam = toc;

% AdaGrad
theta_history_adagrad = theta0;
tic
[theta_adagrad,cost_adagrad,iters_adagrad,theta_history_adagrad,cost_history_adagrad] = ...
    ada_grad(X_train_gd,y_train,theta0,alpha,theta_history_adagrad,lambda);
time_adagrad = toc;

% AdaDelta
theta_history_adadelta = theta0;
tic
[theta_adadelta,cost_adadelta,iters_adadelta,theta_history_adadelta,cost_history_adadelta] = ...
    ada_delta(X_train_gd,y_train,theta0,alpha,theta_history_adadelta,lambda);
time_adadelta = toc;

% RMSProp
theta_history_rmsprop = theta0;
tic
[theta_rmsprop,cost_rmsprop,iters_rmsprop,theta_history_rmsprop,cost_history_rmsprop] = ...
    rmsprop(X_train_gd,y_train,theta0,alpha,theta_history_rmsprop,lambda);
time_rmsprop = toc;

%% 11. Predictions

y_train_pred_fixed = X_train_gd*theta_fixed;
y_val_pred_fixed   = X_val_gd*theta_fixed;
y_test_pred_fixed  = X_test_gd*theta_fixed;

y_train_pred_exact = X_train_gd*theta_exact;
y_val_pred_exact   = X_val_gd*theta_exact;
y_test_pred_exact  = X_test_gd*theta_exact;

y_train_pred_armijo = X_train_gd*theta_armijo;
y_val_pred_armijo   = X_val_gd*theta_armijo;
y_test_pred_armijo  = X_test_gd*theta_armijo;

y_train_pred_cg = X_train_gd*theta_cg;
y_val_pred_cg   = X_val_gd*theta_cg;
y_test_pred_cg  = X_test_gd*theta_cg;

y_train_pred_wolfe = X_train_gd*theta_wolfe;
y_val_pred_wolfe   = X_val_gd*theta_wolfe;
y_test_pred_wolfe  = X_test_gd*theta_wolfe;

y_train_pred_newton = X_train_gd*theta_newton;
y_val_pred_newton = X_val_gd*theta_newton;
y_test_pred_newton = X_test_gd*theta_newton;

y_train_pred_bfgs = X_train_gd*theta_bfgs;
y_val_pred_bfgs = X_val_gd*theta_bfgs;
y_test_pred_bfgs = X_test_gd*theta_bfgs;

y_train_pred_lbfgs = X_train_gd*theta_lbfgs;
y_val_pred_lbfgs = X_val_gd*theta_lbfgs;
y_test_pred_lbfgs = X_test_gd*theta_lbfgs;

y_train_pred_adam = X_train_gd*theta_adam;
y_val_pred_adam   = X_val_gd*theta_adam;
y_test_pred_adam  = X_test_gd*theta_adam;

y_train_pred_adagrad = X_train_gd*theta_adagrad;
y_val_pred_adagrad   = X_val_gd*theta_adagrad;
y_test_pred_adagrad  = X_test_gd*theta_adagrad;

y_train_pred_adadelta = X_train_gd*theta_adadelta;
y_val_pred_adadelta   = X_val_gd*theta_adadelta;
y_test_pred_adadelta  = X_test_gd*theta_adadelta;

y_train_pred_rmsprop = X_train_gd*theta_rmsprop;
y_val_pred_rmsprop   = X_val_gd*theta_rmsprop;
y_test_pred_rmsprop  = X_test_gd*theta_rmsprop;




%% 12. Optimizer Comparison - Cost Difference from Optimum

% Ridge Hessian
H_ridge = H(X_train_gd,y_train,N_train,lambda,theta_star);

% Optimizer names
Optimizer = {'Fixed Step GD'; 'Exact Line Search GD'; 'Armijo GD';...
    'Conjugate Gradient'; 'Wolfe GD'; ...
    'Newton'; 'BFGS'; 'L-BFGS'; ...
    'Adam'; 'AdaGrad'; 'AdaDelta'; 'RMSProp'};

% Store optimizer results
theta_all = [theta_fixed, theta_exact, theta_armijo, theta_cg, ...
    theta_wolfe, theta_newton, theta_bfgs, theta_lbfgs, ...
    theta_adam, theta_adagrad, theta_adadelta, theta_rmsprop];

iterations = [iters_fixed; iters_exact; iters_armijo; iters_cg; ...
    iters_wolfe; iters_newton; iters_bfgs; iters_lbfgs; ...
    iters_adam; iters_adagrad; iters_adadelta; iters_rmsprop];

training_times = [time_fixed; time_exact; time_armijo; time_cg; ...
    time_wolfe; time_newton; time_bfgs; time_lbfgs; ...
    time_adam; time_adagrad; time_adadelta; time_rmsprop];

% Calculate f - f* and gradient norms
cost_gaps = zeros(12,1);
gradient_norms = zeros(12,1);

for i = 1:12

    theta_difference = theta_all(:,i)-theta_star;

    % Exact difference between optimizer cost and optimal cost
    cost_gaps(i) = 0.5*theta_difference'*H_ridge*theta_difference;

    % Gradient norm at final optimizer solution
    gradient_norms(i) = norm(Ridge_Grad(X_train_gd,y_train,N_train,lambda,theta_all(:,i)));

end

% Display results
Optimizer_Results = table(Optimizer,iterations,training_times, ...
    cost_gaps,gradient_norms, ...
    'VariableNames',{'Optimizer','Iterations','Training_Time_s', ...
    'Cost_Gap_f_minus_fstar','Gradient_Norm'});

disp('========== FINAL OPTIMIZER COMPARISON ==========')
fprintf('Closed-form optimal cost f*: %.10f\n\n',f_star);
disp(Optimizer_Results)


%% 13. Cost Convergence Comparison

figure
subplot(3,3,1)
semilogy(cost_history_fixed-f_star,'LineWidth',1.5)
title('Fixed Step GD')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,2)
semilogy(cost_history_exact-f_star,'LineWidth',1.5)
title('Exact Line Search GD')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,3)
semilogy(cost_history_armijo-f_star,'LineWidth',1.5)
title('Armijo GD')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,4)
semilogy(cost_history_cg-f_star,'LineWidth',1.5)
title('Conjugate Gradient')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,5)
semilogy(cost_history_wolfe-f_star,'LineWidth',1.5)
title('Wolfe GD')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,6)
semilogy(cost_history_bfgs-f_star,'LineWidth',1.5)
title('BFGS')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,7)
semilogy(cost_history_lbfgs-f_star,'LineWidth',1.5)
title('L-BFGS')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on

subplot(3,3,8)
plot(cost_history_newton-f_star,'LineWidth',1.5)
title('Newton Method (LINEAR NOT LOGARITHMIC')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
grid on
sgtitle('Cost Convergence Comparison')

predictions = {y_test_pred_fixed, y_test_pred_exact, ...
    y_test_pred_armijo, y_test_pred_cg, ...
    y_test_pred_wolfe, y_test_pred_newton, ...
    y_test_pred_bfgs, y_test_pred_lbfgs};

titles = {'Fixed Step GD','Exact Line Search GD', ...
    'Armijo GD','Conjugate Gradient', ...
    'Wolfe GD','Newton Method','BFGS','L-BFGS'};
figure
for k = 1:8
    subplot(3,3,k)

    scatter(y_test,predictions{k},10,'filled')
    hold on

    plot([min(y_test) max(y_test)], ...
        [min(y_test) max(y_test)],'r--','LineWidth',1.2)

    xlabel('Actual Critical Temperature')
    ylabel('Predicted Critical Temperature')
    title(titles{k})
    grid on
end

sgtitle('Actual vs Predicted Critical Temperature')

residuals = { ...
    y_test-y_test_pred_fixed, ...
    y_test-y_test_pred_exact, ...
    y_test-y_test_pred_armijo, ...
    y_test-y_test_pred_cg, ...
    y_test-y_test_pred_wolfe, ...
    y_test-y_test_pred_newton, ...
    y_test-y_test_pred_bfgs, ...
    y_test-y_test_pred_lbfgs};

figure

for k = 1:8
    subplot(3,3,k)

    histogram(residuals{k},30)

    xlabel('Residual')
    ylabel('Frequency')
    title(titles{k})
    grid on
end

sgtitle('Residual Distribution of Optimization Methods')


figure
hold on

plot(0:length(cost_history_fixed)-1, ...
    max(cost_history_fixed-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_exact)-1, ...
    max(cost_history_exact-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_armijo)-1, ...
    max(cost_history_armijo-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_cg)-1, ...
    max(cost_history_cg-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_wolfe)-1, ...
    max(cost_history_wolfe-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_newton)-1, ...
    max(cost_history_newton-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_bfgs)-1, ...
    max(cost_history_bfgs-f_star,eps),'LineWidth',1.5)

plot(0:length(cost_history_lbfgs)-1, ...
    max(cost_history_lbfgs-f_star,eps),'LineWidth',1.5)

set(gca,'YScale','log')

xlabel('Iteration')
ylabel('Objective Cost - Optimal Cost')
title('Convergence Comparison of Optimization Methods')

legend('Fixed Step GD','Exact Line Search GD', ...
    'Armijo GD','Conjugate Gradient','Wolfe GD', ...
    'Newton Method','BFGS','L-BFGS', ...
    'Location','best')

grid on
hold off
%% 14. Testing Time Comparison

% Test-set prediction times
test_time = zeros(12,1);

test_time(1) = timeit(@() X_test_gd*theta_fixed);
test_time(2) = timeit(@() X_test_gd*theta_exact);
test_time(3) = timeit(@() X_test_gd*theta_armijo);
test_time(4) = timeit(@() X_test_gd*theta_cg);
test_time(5) = timeit(@() X_test_gd*theta_wolfe);
test_time(6) = timeit(@() X_test_gd*theta_newton);
test_time(7) = timeit(@() X_test_gd*theta_bfgs);
test_time(8) = timeit(@() X_test_gd*theta_lbfgs);
test_time(9) = timeit(@() X_test_gd*theta_adam);
test_time(10) = timeit(@() X_test_gd*theta_adagrad);
test_time(11) = timeit(@() X_test_gd*theta_adadelta);
test_time(12) = timeit(@() X_test_gd*theta_rmsprop);

Testing_Results = table(Optimizer,test_time, ...
    'VariableNames',{'Optimizer','Testing_Time_s'});

disp('========== TESTING TIME COMPARISON ==========')
disp(Testing_Results)


%% 15. Actual vs Predicted Values

predictions = {y_test_pred_fixed, ...
    y_test_pred_exact, ...
    y_test_pred_armijo, ...
    y_test_pred_cg, ...
    y_test_pred_wolfe, ...
    y_test_pred_newton, ...
    y_test_pred_bfgs, ...
    y_test_pred_lbfgs};

titles = {'Fixed Step GD', ...
    'Exact Line Search GD', ...
    'Armijo Backtracking GD', ...
    'Conjugate Gradient', ...
    'Wolfe Line Search GD', ...
    'Newton Method', ...
    'BFGS', ...
    'L-BFGS'};

figure
for k = 1:8
    subplot(3,3,k)
    scatter(y_test,predictions{k},10,'filled')
    hold on
    plot([min(y_test) max(y_test)], ...
        [min(y_test) max(y_test)],'r--')
    xlabel('Actual Critical Temperature')
    ylabel('Predicted Critical Temperature')
    title(titles{k})
    grid on
end

sgtitle('Actual vs Predicted Critical Temperature')


%% 16. Adaptive Optimizers - Cost Convergence

figure

plot(cost_history_adam-f_star,'LineWidth',1.5)
hold on
plot(cost_history_adagrad-f_star,'LineWidth',1.5)
plot(cost_history_adadelta-f_star,'LineWidth',1.5)
plot(cost_history_rmsprop-f_star,'LineWidth',1.5)

title('Adaptive Optimizers Convergence')
xlabel('Iteration')
ylabel('Cost Gap (f - f^*)')
legend('Adam','AdaGrad','AdaDelta','RMSProp','Location','best')
grid on
hold off

function [opt, cost, iters, theta_history, cost_history] = ...
    gd_exact(X, y, theta0, theta_history, lambda)

N = length(y);
theta = theta0;

% Ridge regression cost function
Ridge_Cost = @(theta) ...
    (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
    + (lambda/2)*(theta(2:end)'*theta(2:end));

% Ridge regression gradient
Ridge_Grad = @(theta) ...
    (1/N)*X'*(X*theta-y) + lambda*[0;theta(2:end)];

% Ridge Hessian (intercept not regularized)
P = eye(size(X,2));
P(1,1) = 0;

H = (X'*X)/N + lambda*P;

% Stopping criteria
maxIter = 10000;
tol = 1e-6;

% Initialize cost history
cost_history = Ridge_Cost(theta);

for i = 1:maxIter

    % Calculate gradient
    grad = Ridge_Grad(theta);

    % Gradient convergence check
    if norm(grad) < tol
        break
    end

    % Exact line search step size
    denominator = grad'*H*grad;

    if denominator <= 1e-14
        break
    end

    alpha = (grad'*grad)/denominator;

    % Update parameters
    theta = theta-alpha*grad;

    % Store parameter and cost histories
    theta_history(:,end+1) = theta;
    cost_history(end+1) = Ridge_Cost(theta);

    % Check cost reduction over the past 100 iterations
    if length(cost_history) >= 101

        cost_reduction = cost_history(end-100)-cost_history(end);

        if cost_reduction < 1
            break
        end
    end

end

opt = theta;
cost = Ridge_Cost(theta);
iters = size(theta_history,2)-1;

end

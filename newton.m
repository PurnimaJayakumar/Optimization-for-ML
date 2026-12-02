
function [opt, cost, iters, theta_history, cost_history] = newton(X, y, theta0, theta_history, lambda)
alpha=1;
N = length(y);
theta = theta0;
p = length(theta);

Ridge_Cost = @(theta) ...
    (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
    + (lambda/2)*(theta(2:end)'*theta(2:end));

Ridge_Grad = @(theta) ...
    (1/N)*X'*(X*theta-y) + lambda*[0;theta(2:end)];

% Hessian matrix
H = (1/N)*X'*X + lambda*diag([0;ones(p-1,1)]);

tol = 1e-6;
maxIter = 10000;

% Initialize cost history
cost_history = Ridge_Cost(theta);

for i = 1:maxIter

    grad = Ridge_Grad(theta);

    if norm(grad) < tol
        break
    end

    % Newton search direction
    d = -H^-1*grad;

    % Parameter update
    theta_new = theta + alpha*d;

    theta = theta_new;

    theta_history(:,end+1) = theta;
    cost_history(end+1) = Ridge_Cost(theta);

    % Check cost reduction over the past 100 iterations
    if length(cost_history) >= 101

        cost_reduction = cost_history(end-100) - cost_history(end);

        if cost_reduction < 1
            break
        end

    end

end

opt = theta;
cost = Ridge_Cost(theta);
iters = size(theta_history,2)-1;

end

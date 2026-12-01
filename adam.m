
function [opt, cost, iters, theta_history, cost_history] = adam(X, y, theta0, alpha, theta_history, lambda)

N = length(y);

Ridge_Cost = @(theta) ...
    1/(2*N)*(X*theta-y)'*(X*theta-y) ...
    + lambda/2*(theta(2:end)'*theta(2:end));

Ridge_Grad = @(theta) ...
    1/N*X'*(X*theta-y) + lambda*[0;theta(2:end)];

beta1 = 0.9;
beta2 = 0.999;
epsilon = 1e-8;

m = zeros(size(theta0));
v = zeros(size(theta0));

theta = theta0;

% Initialize cost history
cost_history = Ridge_Cost(theta);

maxIter = 10000;
tol = 1e-6;

for i = 1:maxIter

    grad = Ridge_Grad(theta);

    if norm(grad) < tol
        break
    end

    % First moment estimate (momentum)
    m = beta1*m + (1-beta1)*grad;

    % Second moment estimate (RMSProp-style)
    v = beta2*v + (1-beta2)*(grad.^2);

    % Bias correction
    m_hat = m/(1-beta1^i);
    v_hat = v/(1-beta2^i);

    % Parameter update
    theta = theta - alpha*m_hat./(sqrt(v_hat)+epsilon);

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

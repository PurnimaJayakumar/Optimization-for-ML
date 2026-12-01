function [opt, cost, iters, theta_history] = adam(X, y, theta0, alpha, theta_history, lambda)

N = length(y);

Ridge_Cost = @(theta) 1/(2*N)*(X*theta-y)'*(X*theta-y) + lambda/2*theta'*theta;
Ridge_Grad = @(theta) 1/N*X'*(X*theta-y) + lambda*theta;

beta1 = 0.9;
beta2 = 0.999;
epsilon = 1e-8;

m = zeros(size(theta0));
v = zeros(size(theta0));

theta = theta0;

for i = 1:10000

    grad = Ridge_Grad(theta);

    if norm(grad) < 1e-6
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

end

opt = theta;
cost = Ridge_Cost(theta);
iters = i;

end
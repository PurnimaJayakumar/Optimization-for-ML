
function [opt, cost, iters, theta_history] = adagrad(X, y, theta0, alpha, theta_history, lambda)

    Ridge_Cost = @(X,y,N,lambda,theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta'*theta);

    Ridge_Grad = @(X,y,N,lambda,theta) ...
        (1/N)*X'*(X*theta-y) + lambda*theta;

    N = length(y);
    theta = theta0;

    % Accumulated squared gradients
    G = zeros(size(theta));

    % Small constant to avoid division by zero
    epsilon = 1e-8;

    for i = 1:10000

        grad = Ridge_Grad(X,y,N,lambda,theta);

        if norm(grad) < 1e-6
            break
        end

        % Accumulate squared gradients
        G = G + grad.^2;

        % Adaptive parameter update
        theta = theta - alpha*grad./(sqrt(G) + epsilon);

        theta_history(:,end+1) = theta;

    end

    opt = theta;
    cost = Ridge_Cost(X,y,N,lambda,theta);
    iters = i;

end

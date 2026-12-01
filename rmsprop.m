
function [opt, cost, iters, theta_history] = rmsprop(X, y, theta0, alpha, theta_history, lambda)

    Ridge_Cost = @(X,y,N,lambda,theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta'*theta);

    Ridge_Grad = @(X,y,N,lambda,theta) ...
        (1/N)*X'*(X*theta-y) + lambda*theta;

    N = length(y);
    theta = theta0;

    % RMSProp parameters
    beta = 0.9;
    epsilon = 1e-8;

    % Exponential moving average of squared gradients
    G = zeros(size(theta));

    for i = 1:10000

        grad = Ridge_Grad(X,y,N,lambda,theta);

        if norm(grad) < 1e-6
            break
        end

        % Update moving average of squared gradients
        G = beta*G + (1-beta)*(grad.^2);

        % Update parameters
        theta = theta - alpha*grad./(sqrt(G) + epsilon);

        theta_history(:,end+1) = theta;

    end

    opt = theta;
    cost = Ridge_Cost(X,y,N,lambda,theta);
    iters = i;

end

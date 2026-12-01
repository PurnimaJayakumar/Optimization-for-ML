
function [opt, cost, iters, theta_history] = adadelta(X, y, theta0, alpha, theta_history, lambda)

    Ridge_Cost = @(X,y,N,lambda,theta) ...
        (1/(2*N))*(X*theta-y)'*(X*theta-y) ...
        + (lambda/2)*(theta'*theta);

    Ridge_Grad = @(X,y,N,lambda,theta) ...
        (1/N)*X'*(X*theta-y) + lambda*theta;

    N = length(y);
    theta = theta0;

    % AdaDelta parameters
    beta = 0.9;
    epsilon = 1e-6;

    % Moving averages of squared gradients and updates
    E_g2 = zeros(size(theta));
    E_delta2 = zeros(size(theta));

    for i = 1:10000

        grad = Ridge_Grad(X,y,N,lambda,theta);

        if norm(grad) < 1e-6
            break
        end

        % Update moving average of squared gradients
        E_g2 = beta*E_g2 + (1-beta)*(grad.^2);

        % Calculate adaptive parameter updates
        RMS_delta = sqrt(E_delta2 + epsilon);
        RMS_grad = sqrt(E_g2 + epsilon);

        delta_theta = (RMS_delta./RMS_grad).*grad;

        % Update parameters
        theta = theta - delta_theta;

        % Update moving average of squared parameter updates
        E_delta2 = beta*E_delta2 + (1-beta)*(delta_theta.^2);

        theta_history(:,end+1) = theta;

    end

    opt = theta;
    cost = Ridge_Cost(X,y,N,lambda,theta);
    iters = i;

end

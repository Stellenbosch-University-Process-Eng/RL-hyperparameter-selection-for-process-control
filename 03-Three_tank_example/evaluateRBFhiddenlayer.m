function yrnj = evaluateRBFhiddenlayer(NN,State_1,State_2)
    % loop through the RBF neurons
    for j_hidden_fw = 1:1:NN.k_hidden
        if j_hidden_fw <= NN.k_hidden_warm % 2023-06-06
            % output from hidden layer activation function (2022-10-25)
            quadratic_term_X = ( NN.hidden_layer_parameters(2,j_hidden_fw) - State_1 )^2;  % first term of exp argument, 2023-06-06
            quadratic_term_Y = ( NN.hidden_layer_parameters(3,j_hidden_fw) - State_2 )^2;  % second term of exp argument, 2023-06-06
            argument_for_exp = -1*(NN.hidden_layer_parameters(1,j_hidden_fw))^2*(quadratic_term_X + quadratic_term_Y); % exp argument, 2023-06-06
    
        else % if past the nodes
                        
        end
            yrnj(j_hidden_fw) = exp(argument_for_exp); % output of hidden layer activation function, 2022-10-25 (moved 2023-06-06)
    end % end loop through the neurons in the hidden layer

end
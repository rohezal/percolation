#include <iostream>
#include <string>
#include <string_view>
#include <vector>
#include <ranges>
#include <chrono>
#include <fstream>
#include "opencv4/opencv2/opencv.hpp"
// TIP To <b>Run</b> code, press <shortcut actionId="Run"/> or click the <icon src="AllIcons.Actions.Execute"/> icon in the gutter.


unsigned int getSquaredDistance(const cv::Point2i p1, const cv::Point2i p2)
{
    return std::pow(p1.x - p2.x, 2) + std::pow(p1.y - p2.y, 2);
}

std::pair<cv::Point2i, cv::Point2i>  getMaximumDistancePoints(const std::vector<cv::Point2i>& points)
{
    uint32_t distance = 0;
    cv::Point2i a_point;
    cv::Point2i b_point;
    for (int a = 0; a < points.size(); a++)
    {
        //for (int b = a+1; b < points.size(); b++)
        for (int b = 0; b < points.size(); b++)
        {
            const unsigned int new_distance = getSquaredDistance(points[a], points[b]);
            if (new_distance > distance)
            {
                distance = new_distance;
                a_point = points[a];
                b_point = points[b];
            }
        }

    }

    return std::make_pair(a_point, b_point);
}

float calculateMaximumDistance(const std::vector<cv::Point2i>& points)
{
    std::pair<cv::Point2i, cv::Point2i> point_pair = getMaximumDistancePoints(points);
    const float distance = std::sqrt(getSquaredDistance(point_pair.first, point_pair.second));
    return distance;

}

int calculateThreshold(const  cv::Mat& image, const  std::vector<cv::Point2i>& pixels, int old_t, int w)
{
    int best_t = 0;
    for (int i = 0; i < pixels.size(); i++)
    {
            const int new_t = image.at<cv::uint8_t>(pixels[i]);
            best_t = std::max(best_t, new_t);
    }

    return std::max(best_t, old_t) + w ;
}

float calculateRoundnessFC(const int size, const int N)
{
    const float result = (4*size) / (std::numbers::pi * N*N);
    return result;
}

bool isInWindow(cv::Point current_point, cv::Point2i center, int N)
{

    int left_boundary = center.x - N/2;
    int right_boundary = center.x + N/2;
    int top_boundary = center.y - N/2;
    int bottom_boundary = center.y + N/2;

    bool left_test = current_point.x >= left_boundary;
    bool right_test = current_point.x < right_boundary;
    bool top_test = current_point.y >= top_boundary;
    bool bottom_test = current_point.y < bottom_boundary;

    return left_test && right_test && top_test && bottom_test;
}

bool isValidPosition(const cv::Mat& image, const  int x, const  int y)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return x >= 0 && y >= 0 && x < max_x && y < max_y;
}

bool isValidPosition(const cv::Mat& image, const cv::Point2i point)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return point.x >= 0 && point.y >= 0 && point.x < max_x && point.y < max_y;
}

bool isInVector(const cv::Point2i point, const std::vector<cv::Point2i>& pixels)
{
    /*
    for (int i = 0; i < pixels.size(); i++) {
        if (point == pixels[i]) {
            return true;
        }
    }
    return false;*/

    return std::find(pixels.begin(), pixels.end(), point) != pixels.end();
}

std::vector<cv::Point2i> getNeighbours(const std::vector<cv::Point2i>& pixels, const cv::Mat& image)
{
    std::vector<cv::Point2i> visitedPixels;

    for (int i = 0; i < pixels.size(); i++)
    {
        cv::Point2i currentPoint = pixels[i];

        //top left
        cv::Point2i new_pixel;
        new_pixel.x = currentPoint.x-1;
        new_pixel.y = currentPoint.y-1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //top middle
        new_pixel.x = currentPoint.x;
        new_pixel.y = currentPoint.y-1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //top right
        new_pixel.x = currentPoint.x+1;
        new_pixel.y = currentPoint.y-1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }


        //left
        new_pixel.x = currentPoint.x-1;
        new_pixel.y = currentPoint.y;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //middle
        new_pixel.x = currentPoint.x;
        new_pixel.y = currentPoint.y;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //right
        new_pixel.x = currentPoint.x+1;
        new_pixel.y = currentPoint.y;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom left
        new_pixel.x = currentPoint.x-1;
        new_pixel.y = currentPoint.y+1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom middle
        new_pixel.x = currentPoint.x;
        new_pixel.y = currentPoint.y+1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom middle
        new_pixel.x = currentPoint.x+1;
        new_pixel.y = currentPoint.y+1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }
    }
    return visitedPixels;
}

std::pair<std::vector<cv::Point2i>, float> step1to4(const cv::Mat& image, float w, int N, int M, cv::Point2i position) {
    std::vector<cv::Point2i> pixels;
    float threshold = image.at<uint8_t>(position);

    //for starting take the starting pixel and add it to visited pixels aka Dp
    pixels.push_back(position);

    bool window_hit = false;
    int iteration = 0;

    while (!window_hit)
    {

        //std::cout << iteration++ << std::endl;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::vector<cv::Point2i> neighbours  = getNeighbours(pixels, image);


        for (int i = 0; i < neighbours.size(); i++)
        {
            const uint8_t color = image.at<uint8_t>(neighbours[i]);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;

                pixels.push_back(neighbours[i]);
                maximum = std::max(maximum,color);
                if (!isInWindow(neighbours[i],position,N))
                {
                    window_hit  = true;
                    //std::cout << "Window Hit at #pixels: " << pixels.size() << std::endl;
                }

            }
        }

        if (foundThresholdPassingNeighbours == 0)
        {
            uint8_t minimum = 255;
            int index = 0;
            for (int i = 0; i < neighbours.size(); i++)
            {
                const uint8_t color = std::min(minimum,image.at<uint8_t>(neighbours[i]));
                if (minimum > color)
                {
                    minimum = color;
                    index = i;
                }
            }
            maximum = image.at<uint8_t>(neighbours[index]);
            pixels.push_back(neighbours[index]);


        }


        threshold = std::max((float)maximum, threshold) + w;

        //pixels.insert(pixels.end(), neighbours.begin(), neighbours.end());
        neighbours.clear();
    }

    return std::make_pair(pixels,threshold);
}

std::vector<cv::Point2i> step5to8(const cv::Mat& image, std::vector<cv::Point2i>& pixels, float threshold, float w, int N, int M, cv::Point2i centerOfWindow)
{
    //for starting take the starting pixel and add it to visited pixels aka Dp

    bool window_hit = false;

    while (!window_hit)
    {
        window_hit = false;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::vector<cv::Point2i> neighbours  = getNeighbours(pixels, image);

        for (int i = 0; i < neighbours.size(); i++)
        {
            const uint8_t color = image.at<uint8_t>(neighbours[i]);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;
                pixels.push_back(neighbours[i]);
                maximum = std::max(maximum,color);
                if (!isInWindow(neighbours[i],centerOfWindow,N))
                {
                    N = N+2;
                    if (N > M)
                    {
                        window_hit  = true;
                    }
                }
            }
        }

        threshold = std::max((float)maximum, threshold) + w;

        if (foundThresholdPassingNeighbours == 0)
        {
            break;
        }
        neighbours.clear();
    }

    return pixels;
}

bool isValidPosition(const cv::Mat& image, int N, int M, int x, int y)
{
    return (x-M/2 > 0 && x+M/2 < image.cols) && (y-M/2 > 0 && y+M/2 < image.rows);
}

float percolatePixel(const cv::Mat& image, float w, int N, int M, cv::Point2i current_pixel, int skip=-1 )
{
    //std::cout << "Starting with pixel " << current_pixel.x << " " << current_pixel.y << std::endl;
    std::pair<std::vector<cv::Point2i>, float> pixels_threshold = step1to4(image, w, N, M,current_pixel);
    std::vector<cv::Point2i> pixels = pixels_threshold.first;
    float threshold = pixels_threshold.second;


    const float roundness_skip = calculateRoundnessFC(pixels.size(),N);


    if (roundness_skip > 0.8 && skip > 0)
    {
        int avg_color_sum = 0;
        uint8_t min_color = 255;
        for (int i = 0; i < pixels.size(); i++) {
            avg_color_sum += image.at<uint8_t>(pixels[i]);
            min_color = std::min(min_color,image.at<uint8_t>(pixels[i]));
        }

        float avg_color = ((float)avg_color_sum)/pixels.size();
        if (avg_color > 120 && min_color > 80)
        {
            return roundness_skip;
        }
    }




    //std::cout << "\t Step1to4 done: " << pixels.size() << std::endl;
    std::vector<cv::Point2i> percolated_pixels = step5to8(image,pixels,threshold,w,N+2,M,current_pixel);
    //std::cout << "\t Step5to8 done: " << percolated_pixels.size() << std::endl;

    const float roundness = calculateRoundnessFC(percolated_pixels.size(),M);
    return roundness;
}




cv::Mat percolation(const cv::Mat& image, float w, int N, int M, int skip_threshold=-1)
{
    cv::Mat resultImage(image.rows, image.cols,CV_32F,1.0f); // 1.0 because 1.0 is background in percolation


    for (int y = 0; y < image.rows; y++)
    {
        std::cout << "Line: " << y << " of " << image.rows  << std::endl;
        #pragma omp parallel for
        for (int x = 0; x < image.cols; x++)
        {
            if (x % 100 == 0)
            {
                std::cout << "\tLine: " << y << " reached " << x << " of " << image.cols  << std::endl;
            }
            if (isValidPosition(image,N,M,x,y))
            {
                resultImage.at<float>(y,x) = percolatePixel(image, w, N, M, cv::Point2i(x,y),skip_threshold);
            }
        }
    }
    return resultImage;
}


void unittest_isInVector()
{
    std::vector<cv::Point2i> points;
    points.push_back(cv::Point2i(0,0));
    points.push_back(cv::Point2i(1,1));
    points.push_back(cv::Point2i(2,3));
    points.push_back(cv::Point2i(4,4));

    cv::Point2i testpoint = cv::Point2i(1,1) ;
    std::cout << "Should be in points " << isInVector(testpoint,points) << std::endl;

    testpoint = cv::Point2i(2,1) ;

    std::cout << "Should not be in points " << isInVector(testpoint,points) << std::endl;


}

void unittest_isinWindow()
{
    cv::Point2i testpoint = cv::Point2i(14,14) ;
    cv::Point2i center = cv::Point2i(15,15) ;
    int N = 10;
    std::cout << "isInWindow 14,14:  " << isInWindow(testpoint,center,N) << std::endl;
    testpoint = cv::Point2i(2,2) ;
    std::cout << "isInWindow 2,2:  " << isInWindow(testpoint,center,N) << std::endl;

}

int main()
{
    // TIP Press <shortcut actionId="RenameElement"/> when your caret is at the <b>lang</b> variable name to see how CLion can help you rename it.

    //Parameters
    int N = 21;
    int M = 41;
    float Ts_for_FC = 0.6f;
    float w = 1;
    int skip_threshold = 128;

    /*
    unittest_isInVector();
    unittest_isinWindow();
    exit(0);
    */

    //

    std::string image_path = "../data/";
    std::string image_name = "crack_small.png";

    int dot_position = image_name.find_first_of(".");

    std::string image_name_without_extension = image_name;

    if (dot_position != std::string::npos)
    {
        image_name_without_extension = image_name.substr(0,dot_position);
    }

    image_name_without_extension += "-08";

    //auto x = std::views::split(image_name,".").front();


    //cv::Mat image = cv::imread("../data/crack.png");
    cv::Mat image = cv::imread(image_path+image_name);
    cv::Mat gray;

    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    //cv::resize(gray,gray,cv::Size(gray.cols/2,gray.rows/2));

    /*
    cv::imshow("image", gray);
    cv::waitKey();
    */
    auto start = std::chrono::high_resolution_clock::now();

    cv::Mat percolatedImage = percolation(gray,w,N,M,skip_threshold);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);


    std::string skip_string = std::to_string(skip_threshold);
    std::cout << "Runtime: " << duration.count() << std::endl;
    std::ofstream outfile ("../results/runtime_"+image_name_without_extension+"_"+skip_string+".txt");
    outfile << "Runtime: " << duration.count() << std::endl;
    outfile.close();


    cv::Mat output_image;
    percolatedImage.convertTo(output_image, CV_8U, 255.0);
    imwrite("../results/"+image_name_without_extension+"_"+skip_string+"_result_image.png",output_image);
    cv::Mat binary_image;
    cv::threshold(output_image,binary_image,128,255,cv::THRESH_BINARY);
    imwrite("../results/"+image_name_without_extension+"_"+skip_string+"_binary_image.png",binary_image);



    /*
    cv::imshow("image", percolatedImage);
    cv::waitKey();
    */

    return 0;
    // TIP See CLion help at <a href="https://www.jetbrains.com/help/clion/">jetbrains.com/help/clion/</a>. Also, you can try interactive lessons for CLion by selecting 'Help | Learn IDE Features' from the main menu.
}
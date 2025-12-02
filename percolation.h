#ifndef PERCOLATION_PERCOLATION_H
#define PERCOLATION_PERCOLATION_H
#include <iostream>
#include <string>
#include <string_view>
#include <vector>
#include <ranges>
#include <chrono>
#include <fstream>
#include "opencv4/opencv2/opencv.hpp"
#include <omp.h>

int calculateThreshold(const  cv::Mat& image, const  std::vector<cv::Point2i>& pixels, int old_t, int w);
std::pair<std::set<std::pair<int, int>>, float> step1to4SpeedUpQ(const cv::Mat& image, float w, int N, int M, std::pair<int, int> position, std::set<std::pair<int,int> > backgroundPixels, std::set< std::pair<int,int> > crackPixels, const int background_constant);
std::pair<std::set<std::pair<int, int>>, float> step1to4(const cv::Mat& image, float w, int N, int M, std::pair<int, int> position);
std::set<std::pair<int, int>> step5to8(const cv::Mat& image, std::set<std::pair<int, int>>& pixels, float threshold, float w, int N, int M, std::pair<int, int> centerOfWindow);
float percolatePixel(const cv::Mat& image, float w, int N, int M, std::pair<int, int> current_pixel, int skip=-1 );
int calculateBackgroundConstant (const cv::Mat& image);
std::pair<std::set<std::pair<int,int> >, float> percolatePixelSpeedUpQ(const cv::Mat& image, float w, int N, int M, std::pair<int, int> current_pixel, float ts, std::set<std::pair<int,int> >& crack_pixels, std::set<std::pair<int,int> >& background_pixels, int background_constant, float t1_threshold_background);
cv::Mat percolationSpeedUpQParallel(const cv::Mat& image, float w, int N, int M, float ts_threshold_roundness, float t1_threshold_background, const int numthreads);
cv::Mat percolationSpeedUpQ(const cv::Mat& image, float w, int N, int M, float ts_threshold_roundness, float t1_threshold_background, std::set<std::pair<int,int> > & crack_pixels, std::set<std::pair<int,int> >& background_pixels);
cv::Mat percolate(const cv::Mat& image, float w, int N, int M, int skip_threshold=-1);
void filterPixelWithPercolation(const cv::Mat& image, const cv::Point2i& current_pixel, std::map<std::pair<int,int>, float>& crack_pixels, std::map<std::pair<int,int>, float>& background_pixels,  float fc_max, float radius_max, int N, std::set<std::pair<int,int> >& all_classified_pixels);
std::pair<std::map<std::pair<int,int>, float>,  std::map<std::pair<int,int>, float> >  percolationFilter(cv::Mat& image, float fc_max, float radius_max, int M);

unsigned int getSquaredDistance(cv::Point2i p1, cv::Point2i p2);
void renderImage(cv::Mat& image, std::set<std::pair<int,int> >& pixels, float value);
std::pair<cv::Point2i, cv::Point2i>  getMaximumDistancePoints(const std::vector<cv::Point2i>& points);
float calculateMaximumDistance(const std::vector<cv::Point2i>& points);
std::vector<cv::Point2i> getNeighbours(const std::vector<cv::Point2i>& pixels, const cv::Mat& image);
std::set<std::pair<int,int> > getNeighbours(const std::set<std::pair<int,int> >& pixels, const cv::Mat& image, const std::set<std::pair<int,int> >& visitedPixelsPastRuns);
bool isValidPosition(const cv::Mat& image, int N, int M, int x, int y);
bool isValidPosition(const cv::Mat& image, int M, int x, int y);

// inline functions
inline float calculateRoundnessFC(const int size, const float N)
{
    const float result = (4*size) / (std::numbers::pi * N*N);
    return result;
}

inline bool isInWindow(std::pair<int, int> current_point, std::pair<int, int> center, int N)
{

    int left_boundary = center.first - N/2;
    int right_boundary = center.first + N/2;
    int top_boundary = center.second - N/2;
    int bottom_boundary = center.second + N/2;

    bool left_test = current_point.first >= left_boundary;
    bool right_test = current_point.first < right_boundary;
    bool top_test = current_point.second >= top_boundary;
    bool bottom_test = current_point.second < bottom_boundary;

    return left_test && right_test && top_test && bottom_test;
}

inline bool isValidPosition(const cv::Mat& image, const  int x, const  int y)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return x >= 0 && y >= 0 && x < max_x && y < max_y;
}

inline bool isValidPosition(const cv::Mat& image, const cv::Point2i point)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return point.x >= 0 && point.y >= 0 && point.x < max_x && point.y < max_y;
}

inline bool isValidPosition(const cv::Mat& image, const std::pair<int,int> point)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return point.first >= 0 && point.second >= 0 && point.first < max_x && point.second < max_y;
}

inline bool isInVector(const cv::Point2i point, const std::vector<cv::Point2i>& pixels)
{
    return std::find(pixels.begin(), pixels.end(), point) != pixels.end();
}

inline bool isInSet(const cv::Point2i point, const std::set<std::pair<int,int> >& pixels)
{
    const std::pair<int,int> point_pair(point.x,point.y);
    return pixels.contains(point_pair);
}

inline bool isInSet(const std::pair<int,int> point, const std::set<std::pair<int,int> >& pixels)
{
    return pixels.contains(point);
    //return std::find(pixels.begin(), pixels.end(), point_pair) != pixels.end();
}


#endif //PERCOLATION_PERCOLATION_H
